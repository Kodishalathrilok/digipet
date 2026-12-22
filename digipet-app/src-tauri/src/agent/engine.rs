//! The loop that turns one request into one outcome.
//!
//! Ask the provider what to do, validate it, run it through the router,
//! summarise the result, ask again. Stop on a terminal action, on the step
//! limit, or on a repeat.
//!
//! The engine is the only place that holds both a provider and a router, and
//! it deliberately holds them at arm's length: it never lets provider output
//! reach a subsystem without passing `validate_action` and `ToolRouter`, and
//! it never lets a subsystem's raw output reach the provider without passing
//! `summarize`. Everything crossing in either direction is narrowed.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::clarify::{self, Candidate, Pending, Resolution};
use super::command::Intent;
use super::errors::{AgentError, ToolError};
use super::mock;
use super::models::CreateDeliveryArgs;
use super::models::{
    AgentAction, AgentContext, AgentOutcome, ToolCall, ToolResultSummary, TurnRecord,
};
use super::provider::AgentProvider;
use super::router::{validate_action, ToolRouter, MAX_AGENT_STEPS};
use crate::delivery::models::{DeliveryDestination, DeliveryOperation};

/// Minimum gap between requests.
///
/// Push-to-talk makes accidental floods unlikely, but a stuck key or a UI bug
/// should not be able to start deliveries in a tight loop. A second is far
/// below human speaking cadence and far above anything that feels laggy.
const MIN_REQUEST_GAP: Duration = Duration::from_secs(1);

/// How many entries of the audit trail to keep. Enough for a user to see what
/// just happened; bounded so a long session cannot grow it without limit.
const AUDIT_CAPACITY: usize = 200;

/// The confidence below which a spoken request is not acted on.
///
/// **Unset by default, and that is deliberate.** There is no number to justify
/// one yet. The whole evidence base is two readings from the model shootout --
/// 0.786 on a correct transcript and 0.548 on a wrong one, from the same audio
/// -- and the 96 recorded benchmark rows carry no confidence field at all.
///
/// Shipping a plausible-looking 0.6 would repeat a mistake this codebase has
/// already had to undo twice: the score tiers and the coverage floor were both
/// constants that looked reasonable and turned out to be knife-edges once
/// somebody measured them. The mechanism is here; the threshold waits for the
/// distribution that `bench/voice.rs` now records.
///
/// Set `DIGIPET_MIN_CONFIDENCE=0.6` to try one.
fn min_confidence() -> Option<f32> {
    std::env::var("DIGIPET_MIN_CONFIDENCE")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| (0.0..=1.0).contains(v))
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct AuditEntry {
    pub at: i64,
    pub tool: String,
    pub outcome: String,
    /// Only ever an id or a name -- never a path, never arguments verbatim.
    pub detail: String,
}

/// Label each candidate for display, disambiguating only where needed.
///
/// A bare filename is what the user recognises, so that is the default. But two
/// files can share one -- routinely, once DigiPet has delivered anything, since
/// the copy on the Desktop and the original in Downloads are both `Resume.pdf`.
/// Where a name is not unique the folder is appended, because otherwise the
/// list offers the user a choice they have no way to make.
///
/// The folder is a label, never a path, and is only ever compared against --
/// `parent_display` is documented as never accepted back as input.
fn option_labels(candidates: &[Candidate]) -> Vec<String> {
    candidates
        .iter()
        .map(|c| {
            let shared = candidates
                .iter()
                .filter(|o| o.name.eq_ignore_ascii_case(&c.name))
                .count()
                > 1;
            if shared && !c.folder.is_empty() {
                format!("{} \u{2014} {}", c.name, c.folder)
            } else {
                c.name.clone()
            }
        })
        .collect()
}

/// Ask for the next action, under the rule that keeps file choice in Rust.
///
/// **A provider is consulted once per request, for the opening action, and is
/// shown the request and nothing else.** Every later decision -- which
/// candidate, whether to ask, whether to deliver -- is made by the
/// deterministic follow-up in `mock.rs`, from the search results the router
/// produced. No model ever sees a candidate name, a `file_id` or a result.
///
/// This used to be each provider's own business. `CloudLlmProvider` honoured
/// it by delegating locally once there was history; `OllamaProvider` did not,
/// and rendered every candidate into the prompt as `name (id: ...)`. On the
/// frozen intent cases that is how qwen3:1.7b delivered the wrong resume with
/// the ranking correct: `latest_delivers_the_newest_match` shows the ranking
/// putting the right file first, and the model picked another one from the
/// list. A rule each provider has to remember is a rule the next provider
/// forgets, so it lives here. The engine and the benchmark harness's shared
/// `retrieve` both go through this function; nothing else hands a
/// model-backed provider a context.
///
/// Two things are enforced, not one. The context a provider receives is
/// rebuilt from the request alone, so no history reaches it however the
/// caller's context was assembled. And the opening action may only *search*
/// -- or ask, or answer. Every other tool takes an id the provider has never
/// been shown, so a provider proposing one is fabricating it; that is refused
/// here as a policy breach rather than left for the router's id lookup to
/// catch as a miss.
pub(crate) fn next_action(
    provider: &dyn AgentProvider,
    ctx: &AgentContext,
) -> Result<AgentAction, AgentError> {
    let Some(last) = ctx.history.last() else {
        let action = provider.decide(&AgentContext::new(&ctx.request))?;
        if let AgentAction::ToolCall { call } = &action {
            if !matches!(call, ToolCall::SearchFiles(_) | ToolCall::SearchProjects(_)) {
                return Err(AgentError::Tool(ToolError::Rejected(format!(
                    "{} is not a permitted opening action; only a search is",
                    call.name().as_str()
                ))));
            }
        }
        return Ok(action);
    };
    Ok(mock::follow_up(&ctx.request, last))
}

pub struct AgentEngine {
    provider: Arc<dyn AgentProvider>,
    router: Arc<ToolRouter>,
    /// One request at a time. There is one cat.
    busy: AtomicBool,
    last_request: Mutex<Option<Instant>>,
    audit: Mutex<std::collections::VecDeque<AuditEntry>>,
    /// The question the cat is waiting on, if any.
    ///
    /// This is the whole of the conversation state. It lives on the engine
    /// rather than in the UI because the answer has to be resolved against
    /// candidate `file_id`s, and those must never leave the Rust side.
    pending: Mutex<Option<Pending>>,
}

impl AgentEngine {
    pub fn new(provider: Arc<dyn AgentProvider>, router: Arc<ToolRouter>) -> Arc<AgentEngine> {
        Arc::new(AgentEngine {
            provider,
            router,
            busy: AtomicBool::new(false),
            last_request: Mutex::new(None),
            audit: Mutex::new(std::collections::VecDeque::new()),
            pending: Mutex::new(None),
        })
    }

    pub fn provider_name(&self) -> &'static str {
        self.provider.name()
    }

    pub fn audit_trail(&self) -> Vec<AuditEntry> {
        self.audit
            .lock()
            .map(|a| a.iter().cloned().collect())
            .unwrap_or_default()
    }

    fn record(&self, tool: &str, outcome: &str, detail: String) {
        // Printed as well as stored: if the app dies mid-delivery, the console
        // is the only record left.
        eprintln!("[agent] {tool} -> {outcome} ({detail})");
        if let Ok(mut a) = self.audit.lock() {
            if a.len() == AUDIT_CAPACITY {
                a.pop_front();
            }
            a.push_back(AuditEntry {
                at: crate::files::models::now_secs(),
                tool: tool.to_string(),
                outcome: outcome.to_string(),
                detail,
            });
        }
    }

    /// Serve one user request.
    ///
    /// Never returns `Err` for an ordinary failure: the user asked a question
    /// out loud and deserves a sentence back, so every failure path becomes an
    /// `AgentOutcome::Failed` with something speakable in it.
    pub fn handle(&self, request: &str) -> AgentOutcome {
        // Typed input carries no confidence: the user saw what they wrote.
        self.handle_utterance(request, None)
    }

    /// The same request, with the recogniser's opinion of how well it heard it.
    ///
    /// Speech and typing share one engine, so this is the only thing that can
    /// differ between them -- and it is the difference that matters. On this
    /// machine live speech reaches the right file 31% of the time, so a
    /// transcript is not evidence of what the user said in the way typing is.
    pub fn handle_utterance(&self, request: &str, confidence: Option<f32>) -> AgentOutcome {
        if request.trim().is_empty() {
            return AgentOutcome::Failed {
                message: "I did not catch that.".into(),
            };
        }

        // A transcript we do not trust never becomes an action.
        //
        // Checked before `admit()` and before the provider on purpose: it costs
        // no rate-limit budget, no network round trip and no model call, and --
        // most importantly -- it does not touch the pending task. A misheard
        // interjection must not be able to disturb a job already in progress,
        // which is exactly the failure the task-context work just fixed.
        if let Some(min) = min_confidence() {
            if confidence.is_some_and(|c| c < min) {
                self.record(
                    "voice",
                    "low-confidence",
                    format!("{:.2} < {min:.2}, not acted on", confidence.unwrap_or(0.0)),
                );
                return AgentOutcome::NeedsClarification {
                    message: "I did not catch that clearly. Could you say it again?".into(),
                    options: Vec::new(),
                };
            }
        }
        if let Err(e) = self.admit() {
            return AgentOutcome::Failed {
                message: e.to_string(),
            };
        }
        // An outstanding question gets first refusal on the input. Only if the
        // answer turns out to be a fresh command does this fall through to a
        // normal request.
        let out = match self.take_pending() {
            Some(p) => self.answer(request, p),
            None => self.run(request),
        };
        self.busy.store(false, Ordering::SeqCst);
        out
    }

    /// Remove the pending question, if there is a live one.
    ///
    /// Taking rather than peeking: every path out of `answer` either resolves
    /// the question or re-asks it, and re-asking stores a fresh `Pending`. That
    /// makes it impossible to leave a stale question behind on an early return.
    fn take_pending(&self) -> Option<Pending> {
        let mut slot = self.pending.lock().ok()?;
        match slot.take() {
            Some(p) if !p.is_stale() => Some(p),
            // A stale question is simply dropped, and the input it arrived with
            // is treated as the new request it almost certainly is.
            _ => None,
        }
    }

    /// Is a question outstanding? Used by the app layer to describe what it is
    /// doing: an answer is not a new search and should not be logged as one.
    pub fn has_pending(&self) -> bool {
        self.pending
            .lock()
            .map(|p| p.as_ref().is_some_and(|q| !q.is_stale()))
            .unwrap_or(false)
    }

    fn set_pending(&self, p: Option<Pending>) {
        if let Ok(mut slot) = self.pending.lock() {
            *slot = p;
        }
    }

    /// Continue a request that stopped to ask a question.
    fn answer(&self, request: &str, p: Pending) -> AgentOutcome {
        // A task that has already chosen its file is not asking "which one"
        // any more, and running the answer resolver against it would try to
        // match "get it" against a candidate list that has served its purpose.
        // What it needs from this message is what to do with the file.
        if p.is_resolved() {
            return self.continue_resolved(request, p);
        }

        match clarify::resolve(request, &p) {
            Resolution::Picked(i) => {
                let chosen = p.candidates[i].clone();
                let (file_id, name) = (chosen.file_id.clone(), chosen.name.clone());
                self.record("clarify", "answered", format!("{name} ({file_id})"));

                if p.intent == Intent::Find {
                    // The original request only asked where something was.
                    // Answering "which one" does not turn a question into an
                    // instruction to fetch.
                    //
                    // But it does not finish the task either. This reply
                    // *invites* a follow-up -- say "get it" -- so the task has
                    // to survive to hear it. Dropping the pending here was the
                    // bug: the user said exactly what they were told to say and
                    // DigiPet had already forgotten which file they meant.
                    let mut task = p;
                    task.selected = Some(chosen);
                    task.touch();
                    self.set_pending(Some(task));
                    self.record("task", "selected", format!("{name} awaiting instruction"));
                    return AgentOutcome::Responded {
                        message: format!("That one is {name}. Say \"get it\" and I will bring it."),
                    };
                }

                // The same call the provider would have made, through the same
                // router, with the same opaque id. Nothing the user typed
                // becomes a path.
                self.deliver(&file_id, &name)
            }
            Resolution::NewRequest => {
                self.record("clarify", "abandoned", "new request instead".into());
                self.run(request)
            }
            Resolution::Unclear => {
                // Keep the question open. Losing the candidate list here would
                // put the user back where the bug left them.
                let options = option_labels(&p.candidates);
                self.record(
                    "clarify",
                    "unclear",
                    format!("{} still open", options.len()),
                );
                self.set_pending(Some(p));
                AgentOutcome::NeedsClarification {
                    message: "I still could not tell which one you meant.".into(),
                    options,
                }
            }
        }
    }

    /// The next message in a task whose file is already chosen.
    ///
    /// Only Rust decides what happens here. The rules are deterministic and
    /// each one either finishes the task, keeps it, or replaces it -- there is
    /// no path that silently leaves it half-alive.
    ///
    /// The ordering matters. Cancel wins outright; a destination DigiPet cannot
    /// honour is refused **without ending the task**, which is the whole point
    /// of the fix; a fresh named request replaces it; and anything that reads
    /// as "yes, bring it" completes it.
    fn continue_resolved(&self, request: &str, mut p: Pending) -> AgentOutcome {
        let chosen = p.selected.clone().expect("is_resolved");
        let parsed = super::command::parse(request);

        if parsed.intent == Intent::Cancel {
            self.record("task", "cancelled", chosen.name.clone());
            return AgentOutcome::Responded {
                message: "Cancelled.".into(),
            };
        }

        // A destination DigiPet cannot use. Refuse it **by name** and keep the
        // task: the file the user chose is still the file they mean, and making
        // them pick it again for saying the wrong destination is the reported
        // bug in its purest form.
        if let Some(other) = parsed.refused_destination.clone() {
            p.touch();
            let name = chosen.name.clone();
            self.set_pending(Some(p));
            self.record("task", "kept", format!("refused destination, {name} still chosen"));
            return AgentOutcome::Responded {
                message: format!(
                    "I can only bring files to the desktop, not to {other}. \
                     Say \"get it\" and I will bring {name} there."
                ),
            };
        }

        // A fresh request that names something of its own replaces the task.
        // "Actually get my invoice" is a new job, not an answer about the old
        // one.
        if matches!(parsed.intent, Intent::Fetch | Intent::Find)
            && !parsed.query.is_empty()
            && !super::command::is_reference_query(&parsed.query)
        {
            self.record("task", "replaced", parsed.query.clone());
            return self.run(request);
        }

        // "get it", "yes", "okay put it on the desktop" -- an instruction about
        // the file already chosen, carrying no new subject.
        if parsed.intent == Intent::Fetch || super::command::names_desktop(request) {
            self.record("task", "completed", chosen.name.clone());
            return self.deliver(&chosen.file_id, &chosen.name);
        }

        // Anything else leaves the task exactly as it was. An unrelated remark
        // must not quietly mutate or discard a job in progress.
        p.touch();
        let name = chosen.name.clone();
        self.set_pending(Some(p));
        AgentOutcome::Responded {
            message: format!("I still have {name} ready. Say \"get it\" and I will bring it."),
        }
    }

    /// Start a delivery for an already-chosen candidate.
    fn deliver(&self, file_id: &str, name: &str) -> AgentOutcome {
        let call = ToolCall::CreateDeliveryJob(CreateDeliveryArgs {
            file_id: file_id.to_string(),
            destination: DeliveryDestination::Desktop,
            operation: DeliveryOperation::Copy,
        });
        // Validated exactly as a provider-proposed call would be. The clarified
        // path grants no capability the ordinary path does not have.
        if let Err(e) = validate_action(&AgentAction::ToolCall { call: call.clone() }) {
            self.record("clarify", "rejected", e.to_string());
            return AgentOutcome::Failed {
                message: "I tried to do something I am not allowed to do, so I stopped.".into(),
            };
        }
        let (result, summary) = self.router.execute_summarized(&call);
        self.log_call(&call, &summary);
        match result {
            Ok(crate::agent::models::ToolResult::Delivery { delivery_id, .. }) => {
                AgentOutcome::Delivering {
                    delivery_id,
                    message: format!("Fetching {name}."),
                    file_name: name.to_string(),
                }
            }
            _ => AgentOutcome::Failed {
                message: format!("I could not start bringing {name}."),
            },
        }
    }

    /// Rate and concurrency gate.
    fn admit(&self) -> Result<(), AgentError> {
        if self
            .busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(AgentError::RateLimited(
                "I am still working on the last one.".into(),
            ));
        }
        let mut last = self.last_request.lock().unwrap();
        if let Some(prev) = *last {
            if prev.elapsed() < MIN_REQUEST_GAP {
                self.busy.store(false, Ordering::SeqCst);
                return Err(AgentError::RateLimited("One at a time.".into()));
            }
        }
        *last = Some(Instant::now());
        Ok(())
    }

    fn run(&self, request: &str) -> AgentOutcome {
        let mut ctx = AgentContext::new(request);
        // Carried so the final message can name the file rather than its id.
        let mut last_name: Option<String> = None;
        // Carried so that *asking* a question can be answered later. This is
        // the state whose absence was the bug: the engine held `(file_id,
        // name)` pairs, produced a question from their names, and dropped the
        // ids on the way out.
        let mut last_candidates: Vec<Candidate> = Vec::new();
        let intent = super::command::parse(request).intent;
        // Any new run supersedes an unanswered question.
        self.set_pending(None);

        for step in 0..MAX_AGENT_STEPS {
            ctx.step = step;

            let action = match next_action(self.provider.as_ref(), &ctx) {
                Ok(a) => a,
                Err(e) => {
                    self.record("provider", "error", e.to_string());
                    return AgentOutcome::Failed {
                        message: "I could not work out what to do.".into(),
                    };
                }
            };

            if let Err(e) = validate_action(&action) {
                self.record("provider", "rejected", e.to_string());
                return AgentOutcome::Failed {
                    message: "I tried to do something I am not allowed to do, so I stopped.".into(),
                };
            }

            // Does the action still mean what was asked?
            //
            // `validate_action` above answers "is this permitted"; this answers
            // "is this what they said". They are different questions, and the
            // second one is the one Gemini failed: a search for `resume` is
            // entirely permitted, and entirely wrong as a response to "get my
            // latest resume".
            //
            // Checked here rather than in the router because the router sees
            // only the call. A dropped constraint is invisible without the
            // sentence it was dropped from.
            if let Err(lost) = super::constraint::check(request, &action) {
                self.record("constraint", "rejected", lost.as_str().into());
                // A question, not a failure. We know the file but not which
                // one they meant, and inventing the missing half is exactly
                // the behaviour this exists to stop.
                return AgentOutcome::NeedsClarification {
                    message: lost.message(),
                    options: Vec::new(),
                };
            }

            match action {
                AgentAction::Respond { message } => return AgentOutcome::Responded { message },
                AgentAction::NoAction => {
                    return AgentOutcome::Responded {
                        message: "Nothing to do.".into(),
                    }
                }
                AgentAction::NeedsClarification { message, options } => {
                    // Hold the candidates open so the answer has something to
                    // be matched against. Only the ids the search produced are
                    // kept; the user's next sentence selects among them and
                    // never names a file itself.
                    if last_candidates.is_empty() {
                        return AgentOutcome::NeedsClarification { message, options };
                    }
                    // The engine renders the option labels, not the provider.
                    // It is the side that knows the real candidate set, so the
                    // list the user sees always matches the list an answer is
                    // resolved against -- the provider's own `options` were
                    // capped at four while the pending set held ten, which made
                    // "the fifth one" unanswerable. It also means a future
                    // model cannot offer an option that is not a real file.
                    let options = option_labels(&last_candidates);
                    // Log what is actually on offer. Without this the only way
                    // to tell "the answer did not match" from "the file was
                    // never a candidate" is to query the index by hand, and
                    // those two have completely different fixes.
                    self.record("clarify", "asked", options.join(" | "));
                    self.set_pending(Some(Pending {
                        candidates: last_candidates.clone(),
                        intent,
                        asked_at: Instant::now(),
                        selected: None,
                    }));
                    return AgentOutcome::NeedsClarification { message, options };
                }
                AgentAction::ToolCall { call } => {
                    // A provider that re-issues an identical call after seeing
                    // its result is looping, and must be stopped rather than
                    // allowed to burn the whole step budget. The history is the
                    // record of what has already been asked, so it is also what
                    // answers "have we been here before".
                    let sig = call.signature();
                    if ctx.history.iter().any(|t| t.call.signature() == sig) {
                        self.record(call.name().as_str(), "loop", "identical repeat".into());
                        return AgentOutcome::Failed {
                            message: AgentError::Looping.to_string(),
                        };
                    }

                    let (result, summary) = self.router.execute_summarized(&call);
                    self.log_call(&call, &summary);

                    // Remember a candidate name for the closing sentence.
                    if let ToolResultSummary::Files { candidates, .. } = &summary {
                        if let Some((_, n)) = candidates.first() {
                            last_name = Some(n.clone());
                        }
                    }

                    // And the whole list, in case the next decision is a
                    // question. Built from `result` rather than `summary`
                    // because it needs the folder label, and `FileMeta` carries
                    // one. The provider's view stays exactly as narrow as it
                    // was -- this is the trusted engine reading a result it is
                    // already holding, not a widening of the tool boundary.
                    if let Ok(crate::agent::models::ToolResult::Files { results, .. }) = &result {
                        if !results.is_empty() {
                            last_candidates = results
                                .iter()
                                .map(|m| Candidate {
                                    file_id: m.file_id.clone(),
                                    name: m.name.clone(),
                                    folder: m.parent_display.clone(),
                                })
                                .collect();
                        }
                    }

                    // A started delivery is the end of the request. The cat is
                    // walking; nothing the provider says next can improve on
                    // that, and letting it keep calling tools while a delivery
                    // runs is how you get two deliveries.
                    if let Ok(crate::agent::models::ToolResult::Delivery {
                        delivery_id,
                        status,
                    }) = &result
                    {
                        if call.name() == super::tools::ToolName::CreateDeliveryJob {
                            let file_name = last_name.clone().unwrap_or_else(|| "it".into());
                            return AgentOutcome::Delivering {
                                delivery_id: delivery_id.clone(),
                                message: format!("Fetching {file_name}."),
                                file_name,
                            };
                        }
                        if call.name() == super::tools::ToolName::CancelDelivery {
                            return AgentOutcome::Responded {
                                message: "Stopped.".into(),
                            };
                        }
                        let _ = status;
                    }

                    ctx.history.push(TurnRecord { call, summary });
                }
            }
        }

        self.record("engine", "step_limit", format!("{MAX_AGENT_STEPS} steps"));
        AgentOutcome::Failed {
            message: AgentError::StepLimit.to_string(),
        }
    }

    /// Audit one call. Arguments are summarised, never logged verbatim: a
    /// search query is user speech and a file_id plus outcome is enough to
    /// reconstruct what happened.
    fn log_call(&self, call: &ToolCall, summary: &ToolResultSummary) {
        let detail = match summary {
            ToolResultSummary::Files {
                candidates,
                ambiguous,
                ..
            } => {
                format!("{} candidate(s), ambiguous={ambiguous}", candidates.len())
            }
            ToolResultSummary::Projects { candidates } => {
                format!("{} project(s)", candidates.len())
            }
            ToolResultSummary::Delivery {
                delivery_id,
                status,
            } => {
                format!("{delivery_id} {status}")
            }
            ToolResultSummary::Empty => "no results".into(),
            ToolResultSummary::Error(e) => e.clone(),
        };
        // Tools that changed something are labelled distinctly, so scanning a
        // trail for "what did it actually do to my machine" does not mean
        // remembering which of the six names are the mutating ones.
        let outcome = match (
            matches!(summary, ToolResultSummary::Error(_)),
            call.name().is_mutating(),
        ) {
            (true, _) => "error",
            (false, true) => "ok/changed",
            (false, false) => "ok",
        };
        self.record(call.name().as_str(), outcome, detail);
    }
}

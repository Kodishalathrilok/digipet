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

use super::errors::AgentError;
use super::models::{
    AgentAction, AgentContext, AgentOutcome, ToolCall, ToolResultSummary, TurnRecord,
};
use super::provider::AgentProvider;
use super::router::{validate_action, ToolRouter, MAX_AGENT_STEPS};

/// Minimum gap between requests.
///
/// Push-to-talk makes accidental floods unlikely, but a stuck key or a UI bug
/// should not be able to start deliveries in a tight loop. A second is far
/// below human speaking cadence and far above anything that feels laggy.
const MIN_REQUEST_GAP: Duration = Duration::from_secs(1);

/// How many entries of the audit trail to keep. Enough for a user to see what
/// just happened; bounded so a long session cannot grow it without limit.
const AUDIT_CAPACITY: usize = 200;

#[derive(Debug, Clone, serde::Serialize)]
pub struct AuditEntry {
    pub at: i64,
    pub tool: String,
    pub outcome: String,
    /// Only ever an id or a name -- never a path, never arguments verbatim.
    pub detail: String,
}

pub struct AgentEngine {
    provider: Arc<dyn AgentProvider>,
    router: Arc<ToolRouter>,
    /// One request at a time. There is one cat.
    busy: AtomicBool,
    last_request: Mutex<Option<Instant>>,
    audit: Mutex<std::collections::VecDeque<AuditEntry>>,
}

impl AgentEngine {
    pub fn new(provider: Arc<dyn AgentProvider>, router: Arc<ToolRouter>) -> Arc<AgentEngine> {
        Arc::new(AgentEngine {
            provider,
            router,
            busy: AtomicBool::new(false),
            last_request: Mutex::new(None),
            audit: Mutex::new(std::collections::VecDeque::new()),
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
        if request.trim().is_empty() {
            return AgentOutcome::Failed {
                message: "I did not catch that.".into(),
            };
        }
        if let Err(e) = self.admit() {
            return AgentOutcome::Failed {
                message: e.to_string(),
            };
        }
        let out = self.run(request);
        self.busy.store(false, Ordering::SeqCst);
        out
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

        for step in 0..MAX_AGENT_STEPS {
            ctx.step = step;

            let action = match self.provider.decide(&ctx) {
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

            match action {
                AgentAction::Respond { message } => return AgentOutcome::Responded { message },
                AgentAction::NoAction => {
                    return AgentOutcome::Responded {
                        message: "Nothing to do.".into(),
                    }
                }
                AgentAction::NeedsClarification { message, options } => {
                    return AgentOutcome::NeedsClarification { message, options }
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

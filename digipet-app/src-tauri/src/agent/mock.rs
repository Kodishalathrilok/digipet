//! A deterministic provider that needs no model.
//!
//! It exists for three reasons, in order of importance:
//!
//! 1. It makes the tool boundary testable. Every safety property the router
//!    claims can be asserted without a model in the loop, so the tests are
//!    fast and never flaky.
//! 2. It is the reference behaviour. When a real model is plugged in, "does
//!    it do at least what the mock does?" is a concrete bar -- especially the
//!    refusal to guess between similar files.
//! 3. It is a working fallback. If no local model is installed, DigiPet still
//!    fetches files. The app must not be useless without an LLM.
//!
//! It is keyword matching, and it is not pretending otherwise. It handles
//! "fetch my resume"; it does not handle "grab that thing I was editing before
//! lunch". That gap is exactly what a real model is for.

use super::command::{self, Intent};
use super::errors::AgentError;
use super::models::{
    AgentAction, AgentContext, CreateDeliveryArgs, DeliveryIdArgs, SearchFilesArgs, ToolCall,
    ToolResultSummary, TurnRecord,
};
use crate::delivery::models::{DeliveryDestination, DeliveryOperation};

pub struct MockAgentProvider;

impl MockAgentProvider {
    pub fn new() -> MockAgentProvider {
        MockAgentProvider
    }
}

impl Default for MockAgentProvider {
    fn default() -> Self {
        MockAgentProvider::new()
    }
}

impl super::provider::AgentProvider for MockAgentProvider {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn decide(&self, ctx: &AgentContext) -> Result<AgentAction, AgentError> {
        match ctx.history.last() {
            // Nothing has run yet: read the request.
            None => Ok(first_action(&ctx.request)),
            Some(turn) => Ok(follow_up(&ctx.request, turn)),
        }
    }
}

// ------------------------------------------------------------------ step one

fn first_action(request: &str) -> AgentAction {
    let parsed = command::parse(request);

    match parsed.intent {
        Intent::Cancel => {
            // Cancelling needs an id, and the mock has no memory of past turns
            // beyond this request. Rather than cancel "whatever is running" --
            // which is a guess with a side effect -- it says what it needs.
            AgentAction::Respond {
                message: "Tell me which delivery to cancel, or press the stop button.".into(),
            }
        }
        // No command verb was heard. Almost always this is speech that was not
        // meant as an instruction, or a transcript too damaged to read as one.
        // Either way, guessing would mean acting on a remark.
        Intent::Unknown => match parsed.refused_destination {
            // Unless a destination was named. "email this to my documents" has
            // no verb this system knows, but it is unambiguously a request for
            // something it cannot do, and saying so beats asking to rephrase.
            Some(other) => AgentAction::Respond {
                message: format!("I can only bring files to the desktop, not to {other}."),
            },
            None => AgentAction::Respond {
                message: "Ask me to fetch a file by name, like \"fetch my resume\".".into(),
            },
        },
        Intent::Fetch | Intent::Find => {
            if parsed.query.is_empty() {
                return AgentAction::NeedsClarification {
                    message: "Which file should I fetch?".into(),
                    options: Vec::new(),
                };
            }
            // A destination the system cannot honour is refused before the cat
            // moves, not after the file lands in the wrong place.
            if let Some(other) = parsed.refused_destination {
                return AgentAction::Respond {
                    message: format!("I can only bring files to the desktop, not to {other}."),
                };
            }
            AgentAction::ToolCall {
                call: ToolCall::SearchFiles(SearchFilesArgs {
                    query: parsed.query,
                    extension: parsed.extension,
                    ..Default::default()
                }),
            }
        }
    }
}

// ----------------------------------------------------------------- step two+

/// Every decision after the opening search, for every provider.
///
/// `engine::next_action` calls this directly once there is history, so this
/// function -- not whichever model read the request -- is what chooses a file,
/// asks a question, or declines. It is deterministic and sees the router's
/// summary, which is the only place candidate ids exist on the agent side.
pub(crate) fn follow_up(request: &str, turn: &TurnRecord) -> AgentAction {
    let parsed = command::parse(request);
    let intent = parsed.intent;

    // Name the words that were actually searched for, not the words this
    // module would have searched for.
    //
    // These are the same string when the mock is driving, because
    // `first_action` builds the call from `parsed.query`. They come apart the
    // moment a different provider is in front: asked to "find the presentation
    // I edited last week", the cloud brain searched for one thing and the
    // message reported `command::parse`'s reading of the sentence, telling the
    // user DigiPet had looked for something it never looked for.
    //
    // The executed call is right there in the turn, so take it from the
    // evidence rather than re-deriving it.
    //
    // Taken verbatim, *including when it is empty*. A search can legitimately
    // run on filters alone -- "get the PDF I changed this morning" became an
    // extension and a time bound with no words at all -- and substituting the
    // parser's reading there would reintroduce the same lie in a narrower
    // case. An empty subject falls through to "I could not find that.", which
    // claims nothing.
    //
    // Safe for the keyword provider because `first_action` never emits a
    // search with an empty query; it asks instead.
    let subject = match &turn.call {
        ToolCall::SearchFiles(args) => args.query.trim().to_string(),
        _ => parsed.query,
    };

    match &turn.summary {
        ToolResultSummary::Empty => AgentAction::Respond {
            message: if subject.is_empty() {
                "I could not find that.".into()
            } else {
                format!("I could not find anything matching \"{subject}\".")
            },
        },

        ToolResultSummary::Error(e) => AgentAction::Respond {
            message: format!("I could not do that: {e}"),
        },

        ToolResultSummary::Files {
            candidates,
            ambiguous,
            inconclusive,
        } => {
            // The one rule worth stating twice: when the search itself says it
            // cannot choose, neither does the agent. Delivering the wrong file
            // silently is worse than asking a question.
            if *ambiguous && candidates.len() > 1 {
                return AgentAction::NeedsClarification {
                    message: "I found a few that match. Which one?".into(),
                    options: candidates.iter().take(4).map(|(_, n)| n.clone()).collect(),
                };
            }
            // A different failure with the same remedy. The check above needs
            // two candidates to compare; this one fires when there is a single
            // weak match, which is exactly what a misheard command produces.
            // Without it, "Get team students and we'll see." delivered a file.
            if *inconclusive {
                return AgentAction::NeedsClarification {
                    message: "I did not catch that clearly. Did you mean one of these?".into(),
                    options: candidates.iter().take(4).map(|(_, n)| n.clone()).collect(),
                };
            }
            let Some((file_id, name)) = candidates.first() else {
                return AgentAction::Respond {
                    message: "I could not find that.".into(),
                };
            };
            if intent == Intent::Find {
                // "where is my resume" is answered, not acted on. Fetching
                // something the user only asked about is a side effect they
                // did not request.
                return AgentAction::Respond {
                    message: format!("I found {name}. Say \"fetch\" and I will bring it over."),
                };
            }
            AgentAction::ToolCall {
                call: ToolCall::CreateDeliveryJob(CreateDeliveryArgs {
                    file_id: file_id.clone(),
                    destination: DeliveryDestination::Desktop,
                    operation: DeliveryOperation::Copy,
                }),
            }
        }

        ToolResultSummary::Projects { candidates } => match candidates.first() {
            None => AgentAction::Respond {
                message: "I could not find that project.".into(),
            },
            Some((_, name)) => AgentAction::Respond {
                message: format!("I found the project {name}."),
            },
        },

        ToolResultSummary::Delivery { .. } => AgentAction::Respond {
            message: "On my way.".into(),
        },
    }
}

// The parsing that used to live here -- words_of, intent_of, subject_of,
// extension_of, named_other_destination -- has moved to `command.rs` and been
// rebuilt. It was subtractive: strip the words it knew, keep the rest as the
// query. On clean input that reads fine, and on a real transcript it turned
// "I don't know, fetch my files. Yeah." into the query `don t know files yeah`.
// The replacement anchors on the command verb instead, so preamble and trailing
// acknowledgements are excluded by position rather than by being listed.

/// The mock never issues these, but the type must stay reachable so a future
/// provider swap does not need a new variant.
#[allow(dead_code)]
fn cancel(delivery_id: &str) -> AgentAction {
    AgentAction::ToolCall {
        call: ToolCall::CancelDelivery(DeliveryIdArgs {
            delivery_id: delivery_id.to_string(),
        }),
    }
}

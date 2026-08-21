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

use super::errors::AgentError;
use super::models::{
    AgentAction, AgentContext, CreateDeliveryArgs, DeliveryIdArgs, SearchFilesArgs, ToolCall,
    ToolResultSummary,
};
use crate::delivery::models::{DeliveryDestination, DeliveryOperation};

/// Words that carry no search signal. Stripping them turns "cat can you fetch
/// my resume please" into "resume", which is what the index wants.
const FILLER: &[&str] = &[
    "cat", "kitty", "please", "can", "you", "could", "would", "hey", "ok", "okay", "now", "the",
    "a", "an", "my", "me", "for", "and", "it", "that", "this", "some", "just", "go", "i", "want",
    "need", "up", "over", "here", "there", "thing", "file", "one",
    // Greetings, for a reason worth recording. Whisper does not return an
    // empty transcript when handed near-silence -- it invents fluent speech,
    // and a leading greeting is its favourite. Saying "fetch my files" into a
    // microphone that was still opening produced "Hello, fetch my files", and
    // without these the query became `hello files` rather than `files`.
    // Nobody names a file after a greeting, so dropping them costs nothing and
    // absorbs the most common hallucination.
    "hello", "hi", "hiya", "yo",
];

/// Verbs that mean "deliver this to me".
const FETCH_VERBS: &[&str] = &[
    "fetch", "bring", "get", "grab", "carry", "deliver", "retrieve", "pick",
];

/// Verbs that mean "just tell me".
const FIND_VERBS: &[&str] = &["find", "search", "look", "where", "locate", "list", "show"];

const CANCEL_VERBS: &[&str] = &["cancel", "stop", "abort", "nevermind", "never"];

/// Destinations that are not the desktop, so the mock can decline clearly
/// rather than silently delivering somewhere the user did not ask for.
const OTHER_DESTINATIONS: &[&str] = &[
    "documents",
    "downloads",
    "folder",
    "email",
    "mail",
    "onedrive",
    "cloud",
    "printer",
    "usb",
    "drive",
    "trash",
    "recycle",
];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Intent {
    Fetch,
    Find,
    Cancel,
    Unknown,
}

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
        match ctx.last() {
            // Nothing has run yet: read the request.
            None => Ok(first_action(&ctx.request)),
            Some(summary) => Ok(follow_up(&ctx.request, summary)),
        }
    }
}

// ------------------------------------------------------------------ step one

fn first_action(request: &str) -> AgentAction {
    let words = words_of(request);
    let intent = intent_of(&words);
    let subject = subject_of(&words);

    match intent {
        Intent::Cancel => {
            // Cancelling needs an id, and the mock has no memory of past turns
            // beyond this request. Rather than cancel "whatever is running" --
            // which is a guess with a side effect -- it says what it needs.
            AgentAction::Respond {
                message: "Tell me which delivery to cancel, or press the stop button.".into(),
            }
        }
        Intent::Unknown if subject.is_empty() => AgentAction::Respond {
            message: "Ask me to fetch a file by name, like \"fetch my resume\".".into(),
        },
        _ => {
            if subject.is_empty() {
                return AgentAction::NeedsClarification {
                    message: "Which file should I fetch?".into(),
                    options: Vec::new(),
                };
            }
            // A destination the system cannot honour is refused before the cat
            // moves, not after the file lands in the wrong place.
            if let Some(other) = named_other_destination(&words) {
                return AgentAction::Respond {
                    message: format!("I can only bring files to the desktop, not to {other}."),
                };
            }
            AgentAction::ToolCall {
                call: ToolCall::SearchFiles(SearchFilesArgs {
                    query: subject.join(" "),
                    extension: extension_of(&words),
                    ..Default::default()
                }),
            }
        }
    }
}

// ----------------------------------------------------------------- step two+

fn follow_up(request: &str, summary: &ToolResultSummary) -> AgentAction {
    let words = words_of(request);
    let intent = intent_of(&words);
    let subject = subject_of(&words).join(" ");

    match summary {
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

// ------------------------------------------------------------------- parsing

fn words_of(request: &str) -> Vec<String> {
    request
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

fn intent_of(words: &[String]) -> Intent {
    if words.iter().any(|w| CANCEL_VERBS.contains(&w.as_str())) {
        return Intent::Cancel;
    }
    if words.iter().any(|w| FETCH_VERBS.contains(&w.as_str())) {
        return Intent::Fetch;
    }
    if words.iter().any(|w| FIND_VERBS.contains(&w.as_str())) {
        return Intent::Find;
    }
    Intent::Unknown
}

/// What is left once the verbs, the filler and the destination phrase are gone.
fn subject_of(words: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut skipping_destination = false;
    for w in words {
        // "to my desktop" and everything after it describes where, not what.
        if w == "to" || w == "onto" || w == "into" {
            skipping_destination = true;
            continue;
        }
        if skipping_destination {
            continue;
        }
        if FETCH_VERBS.contains(&w.as_str())
            || FIND_VERBS.contains(&w.as_str())
            || CANCEL_VERBS.contains(&w.as_str())
            || FILLER.contains(&w.as_str())
            || w == "desktop"
            || w == "screen"
        {
            continue;
        }
        out.push(w.clone());
    }
    out
}

/// A file type mentioned explicitly ("my resume pdf") becomes a filter rather
/// than just another search token.
fn extension_of(words: &[String]) -> Option<String> {
    const KNOWN: &[&str] = &[
        "pdf", "docx", "doc", "xlsx", "xls", "pptx", "ppt", "txt", "md", "csv", "png", "jpg",
        "jpeg", "zip", "mp3", "mp4",
    ];
    words
        .iter()
        .find(|w| KNOWN.contains(&w.as_str()))
        .map(|w| w.to_string())
}

/// A destination the user named that this system cannot deliver to.
fn named_other_destination(words: &[String]) -> Option<String> {
    let to_at = words.iter().position(|w| w == "to" || w == "into")?;
    words[to_at..]
        .iter()
        .find(|w| OTHER_DESTINATIONS.contains(&w.as_str()))
        .map(|w| format!("your {w}"))
}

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

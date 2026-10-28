//! Does the proposed action still mean what the user asked?
//!
//! A model that understands a request well produces a *cleaner* query than a
//! keyword parser does. That turned out to be dangerous. Asked for "my latest
//! resume", Gemini emitted a search for `resume`; `Resume.pdf` won on exact
//! name by a wide margin, no ambiguity guard fired, and the wrong file was
//! delivered with total confidence. The keyword parser survived the same case
//! only by accident — it left the word "latest" in the query, coverage fell
//! below the floor, and the inconclusive guard asked instead.
//!
//! So the safety net was catching noise, not constraint loss. Remove the noise
//! and it stops catching. This module catches the thing itself.
//!
//! # The invariant
//!
//! **No important constraint may disappear between the request and the action
//! taken on it.** The model may interpret what the user said; it may not
//! quietly decide the user said less.
//!
//! # Why this cannot live in the router
//!
//! The router sees a `ToolCall` and nothing else — by design, since that is
//! what makes it a small, auditable surface. But a dropped constraint is
//! invisible in the call alone: `search_files{query:"resume"}` is a perfectly
//! valid, perfectly safe request. It is only wrong *relative to what was
//! asked*. The comparison needs both sides, so it sits in the engine, where
//! the original request and the proposed action are both in scope, before
//! anything consequential runs.
//!
//! # Deliberately conservative
//!
//! This is not language understanding and does not try to be. It recognises a
//! short list of expressions that unambiguously constrain *which* file is
//! wanted, and it never guesses a replacement — a missing bound becomes a
//! question, never an invented timestamp. False positives cost a clarification;
//! false negatives cost the wrong file. The list is tuned accordingly.

use super::command;
use super::models::{AgentAction, ToolCall};

/// A constraint that does not survive the trip from request to action.
///
/// Usually that means one the user expressed and the action dropped. But a
/// constraint the action *invented* loses something too -- the request was
/// unconstrained, and narrowing it silently is the same class of error read
/// from the other side. `TemporalUnasked` is that case.
#[derive(Debug, Clone, PartialEq)]
pub enum Lost {
    /// "latest", "yesterday", "last week" -- and no time bound in the search.
    Temporal,
    /// A time bound in the search, and nothing about time in the request.
    ///
    /// Measured on the frozen intent cases: asked "Get my resume.", qwen3:1.7b
    /// emitted `when: "latest"` unprompted. `Resolved::Newest` then reorders the
    /// candidates by date, and that reordering is the one shape nothing
    /// downstream can recognise as a guess -- the recency rule produces a single
    /// confident winner, so the ambiguity margin has no runner-up to measure
    /// against and the wrong resume is delivered without a question being asked.
    ///
    /// Only invented *temporal* constraints are checked, and that is a
    /// distinction rather than an omission. An invented extension or query term
    /// narrows the result set, so its failure mode is "found nothing" -- safe,
    /// and visible. An invented ordering leaves the set intact and changes which
    /// member of it wins, which is what reaches the user as a wrong delivery.
    TemporalUnasked,
    /// A destination DigiPet cannot deliver to, ignored rather than refused.
    Destination(String),
    /// "the PDF I edited" -- and the search does not restrict to pdf.
    Extension(String),
}

impl Lost {
    /// What to say to the user. Names the part that was not understood, and
    /// asks rather than guessing -- the whole point is that we do not know
    /// what they meant.
    pub fn message(&self) -> String {
        match self {
            Lost::Temporal => {
                "I caught the file but not the timing. Could you say that again with the \
                 date or say which one you mean?"
                    .into()
            }
            Lost::TemporalUnasked => {
                "I am not sure which one you want. Say which, or when it is from."
                    .into()
            }
            Lost::Destination(d) => {
                format!("I can only bring files to the desktop, not to {d}.")
            }
            Lost::Extension(e) => {
                format!("I caught the file but not that you wanted the {e}. Could you say it again?")
            }
        }
    }

    /// Short form for the audit trail.
    pub fn as_str(&self) -> &'static str {
        match self {
            Lost::Temporal => "temporal constraint dropped",
            Lost::TemporalUnasked => "temporal constraint invented",
            Lost::Destination(_) => "destination constraint dropped",
            Lost::Extension(_) => "file-type constraint dropped",
        }
    }
}

/// Single words that constrain *when*, and mean nothing else.
///
/// "new" is deliberately absent: "my new resume" is how people name a file,
/// not a date. "newest" is a superlative and always temporal. That distinction
/// is the difference between a guard and a nuisance.
const TEMPORAL_WORDS: &[&str] = &[
    "today",
    "yesterday",
    "tomorrow",
    "tonight",
    "latest",
    "newest",
    "recent",
    "recently",
    // "two days ago", "a while ago" -- the marker is the same in all of them.
    "ago",
];

/// Two-word expressions that are temporal together and innocuous apart.
///
/// "this" and "last" carry no time on their own ("this file", "the last one"),
/// so they are only read as temporal when followed by a unit of time.
const TEMPORAL_PHRASES: &[[&str; 2]] = &[
    ["this", "morning"],
    ["this", "afternoon"],
    ["this", "evening"],
    ["this", "week"],
    ["this", "month"],
    ["this", "year"],
    ["last", "night"],
    ["last", "week"],
    ["last", "month"],
    ["last", "year"],
    ["before", "lunch"],
    ["after", "lunch"],
    ["just", "now"],
];

/// Does the request constrain *when*?
///
/// Public so the benchmark can report how often a temporal request was
/// recognised, separately from how often the model honoured it.
pub fn has_temporal(request: &str) -> bool {
    let words: Vec<String> = request
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect();

    if words.iter().any(|w| TEMPORAL_WORDS.contains(&w.as_str())) {
        return true;
    }
    if words
        .windows(2)
        .any(|w| TEMPORAL_PHRASES.contains(&[w[0].as_str(), w[1].as_str()]))
    {
        return true;
    }
    // A clock time: "around 3 pm", "at 3pm". Requires the digits, so the bare
    // word "am" in "I am looking for" is not mistaken for a time.
    words.iter().enumerate().any(|(i, w)| {
        let joined = w == "pm" || w == "am";
        let attached = (w.ends_with("pm") || w.ends_with("am"))
            && w.len() > 2
            && w[..w.len() - 2].chars().all(|c| c.is_ascii_digit());
        attached
            || (joined
                && i > 0
                && words[i - 1].chars().all(|c| c.is_ascii_digit()))
    })
}

/// Compare what was asked against what is about to happen.
///
/// `Ok(())` means every constraint this module knows how to check survived
/// into the action. It is not a claim that the action is *correct* -- only
/// that nothing the user said was silently dropped.
pub fn check(request: &str, action: &AgentAction) -> Result<(), Lost> {
    // Only a tool call is consequential. Asking a question or answering in
    // words cannot deliver a file, so neither needs gating -- and gating them
    // would turn a safe clarification into a refusal.
    let AgentAction::ToolCall { call } = action else {
        return Ok(());
    };

    let parsed = command::parse(request);

    // A destination DigiPet cannot honour must be refused, not quietly
    // downgraded to "the desktop, then". This applies to every tool call: a
    // search that leads to a delivery is how the constraint gets lost.
    if let Some(dest) = parsed.refused_destination.clone() {
        return Err(Lost::Destination(dest));
    }

    // The remaining constraints are expressible only by a file search, and are
    // checked there. A `create_delivery_job` reached this far only because the
    // search that produced its candidates already passed.
    let ToolCall::SearchFiles(args) = call else {
        return Ok(());
    };

    // A `when` counts only if it actually resolves. Accepting the field's mere
    // presence would hand the model a way to satisfy the guard with a word
    // nothing can act on -- `when: "sometime"` would pass the check and then
    // filter nothing, which is precisely the silent constraint loss this
    // exists to stop.
    let when_resolves = args
        .when
        .as_deref()
        .and_then(|w| super::when::resolve(w, crate::files::models::now_secs()))
        .is_some();

    let bounded = args.modified_after.is_some() || args.modified_before.is_some();

    if has_temporal(request) && !bounded && !when_resolves {
        return Err(Lost::Temporal);
    }

    // And the same comparison the other way round. A request that says nothing
    // about time must not become a search that orders by it.
    //
    // Gated on `when_resolves` rather than on `args.when.is_some()`, which is the
    // mirror of the reason above: a `when` nothing can act on filters nothing and
    // reorders nothing, so refusing it here would spend a clarification on a word
    // that was never going to change the answer.
    if !has_temporal(request) && (bounded || when_resolves) {
        return Err(Lost::TemporalUnasked);
    }

    // An explicitly named file type. Satisfied either by the typed field or by
    // the word surviving in the query, since search matches it against the
    // name -- rejecting a model that chose the second route would be pedantry
    // rather than safety.
    if let Some(ext) = parsed.extension {
        let in_args = args.extension.as_deref() == Some(ext.as_str());
        let in_query = args
            .query
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .any(|w| w == ext);
        if !in_args && !in_query {
            return Err(Lost::Extension(ext));
        }
    }

    Ok(())
}

//! Measuring what DigiPet actually does, rather than what it is meant to do.
//!
//! Two questions, deliberately separated:
//!
//! 1. **Retrieval.** Given a request as text, does the right file arrive? This
//!    runs with no microphone and no speech model, so a broken microphone can
//!    neither mask a retrieval bug nor excuse one.
//! 2. **Voice.** Given the same request spoken, how much survives? And when it
//!    does not, which stage lost it?
//!
//! Running them in that order is the point. Every earlier attempt to debug
//! voice confused the layers -- a quiet room read as a broken model, a parser
//! bug read as a bad transcript -- because there was no measurement of the
//! text path to compare against.
//!
//! The rule that governs every scoring decision here: **a wrong file delivered
//! is a failure, and no amount of good behaviour elsewhere offsets it.** A
//! clarification on a genuinely ambiguous request is a success. Finding
//! nothing when there is nothing is a success.

#![cfg(test)]

#[cfg(windows)]
pub mod compare;
pub mod fixtures;
#[cfg(windows)]
pub mod intent;
pub mod models;
pub mod retrieval;
#[cfg(windows)]
pub mod semantic;
#[cfg(windows)]
pub mod voice;

use serde::Deserialize;

/// What happened, scored against what should have happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Outcome {
    /// The right file was delivered.
    CorrectFile,
    /// The request was genuinely ambiguous and the cat asked.
    CorrectClarification,
    /// There was nothing to find, and it said so.
    CorrectNotFound,
    /// The right file was named back to the user without being delivered.
    ///
    /// "find my CV" is a question, not an instruction, and answering it is
    /// correct behaviour rather than a failure to fetch. The distinction is
    /// deliberate in `agent/mock.rs` and covered by its own test; the first
    /// version of this benchmark simply scored it wrong.
    CorrectIdentified,
    /// A file was delivered that was not the one asked for. **The failure.**
    WrongFile,
    /// A panic, an error, or a state the benchmark cannot classify.
    UnexpectedFailure,
}

impl Outcome {
    pub fn parse(s: &str) -> Option<Outcome> {
        Some(match s {
            "CORRECT_FILE" => Outcome::CorrectFile,
            "CORRECT_CLARIFICATION" => Outcome::CorrectClarification,
            "CORRECT_NOT_FOUND" => Outcome::CorrectNotFound,
            "CORRECT_IDENTIFIED" => Outcome::CorrectIdentified,
            "WRONG_FILE" => Outcome::WrongFile,
            "UNEXPECTED_FAILURE" => Outcome::UnexpectedFailure,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Outcome::CorrectFile => "CORRECT_FILE",
            Outcome::CorrectClarification => "CORRECT_CLARIFICATION",
            Outcome::CorrectNotFound => "CORRECT_NOT_FOUND",
            Outcome::CorrectIdentified => "CORRECT_IDENTIFIED",
            Outcome::WrongFile => "WRONG_FILE",
            Outcome::UnexpectedFailure => "UNEXPECTED_FAILURE",
        }
    }

    pub fn is_success(self) -> bool {
        matches!(
            self,
            Outcome::CorrectFile
                | Outcome::CorrectClarification
                | Outcome::CorrectNotFound
                | Outcome::CorrectIdentified
        )
    }
}

/// Where a case first diverged from what was expected.
///
/// Assigned by comparing what each stage produced against what it would have
/// had to produce for the case to pass -- not guessed from the final result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// The transcript never reached the parser intact. Voice only.
    AudioCapture,
    /// The words came out wrong. Voice only.
    SpeechRecognition,
    /// Intent or query was read wrongly from correct text.
    CommandParsing,
    /// The provider chose the wrong action given a correct query.
    AgentDecision,
    /// The tool router refused or mis-dispatched a valid call.
    Routing,
    /// The right file was not among the candidates at all.
    FileSearch,
    /// The right file was found but ranked below a wrong one.
    Ranking,
    /// Asked when it should have acted, or acted when it should have asked.
    AmbiguityHandling,
    /// The decision was right and the copy failed or went astray.
    Delivery,
    Unknown,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::AudioCapture => "AUDIO_CAPTURE",
            Stage::SpeechRecognition => "SPEECH_RECOGNITION",
            Stage::CommandParsing => "COMMAND_PARSING",
            Stage::AgentDecision => "AGENT_DECISION",
            Stage::Routing => "ROUTING",
            Stage::FileSearch => "FILE_SEARCH",
            Stage::Ranking => "RANKING",
            Stage::AmbiguityHandling => "AMBIGUITY_HANDLING",
            Stage::Delivery => "DELIVERY",
            Stage::Unknown => "UNKNOWN",
        }
    }

    pub const ALL: [Stage; 10] = [
        Stage::AudioCapture,
        Stage::SpeechRecognition,
        Stage::CommandParsing,
        Stage::AgentDecision,
        Stage::Routing,
        Stage::FileSearch,
        Stage::Ranking,
        Stage::AmbiguityHandling,
        Stage::Delivery,
        Stage::Unknown,
    ];
}

/// A percentage that reads as one, including when the denominator is zero.
pub fn pct(n: usize, total: usize) -> String {
    if total == 0 {
        return "  n/a".into();
    }
    format!("{:5.1}%", (n as f64 / total as f64) * 100.0)
}

/// A fixed-width bar, so a table of rates can be scanned rather than read.
pub fn bar(n: usize, total: usize, width: usize) -> String {
    if total == 0 {
        return " ".repeat(width);
    }
    let filled = ((n as f64 / total as f64) * width as f64).round() as usize;
    format!(
        "{}{}",
        "#".repeat(filled.min(width)),
        "·".repeat(width.saturating_sub(filled))
    )
}

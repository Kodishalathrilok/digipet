//! The clarification conversation, end to end.
//!
//! The reported bug: "get my resume" produced a question, and answering it
//! with "Resume(2)" started a brand-new search for a file of that name. The
//! candidate list the question was built from had been discarded, so the
//! answer had nothing to be matched against.
//!
//! These use "the digipet report" rather than "my resume" because in the
//! fixture corpus "resume" is *not* ambiguous -- `Resume.pdf` is an exact stem
//! match at 1.0 against 0.8 prefixes, which is the exact-match dominance doing
//! its job. The report cluster is genuinely ambiguous, three names inside
//! 0.001 of each other, so it is what the conversation has to survive. The
//! literal "Resume(2)" answer is covered by the matcher unit tests in
//! `clarify.rs`.
//!
//! These drive the real engine, the real router, the real search and the real
//! delivery FSM. Only the destination is redirected, through the same
//! `#[cfg(test)]` seam the retrieval benchmark uses -- writing to a live
//! Desktop from a test is not acceptable.
//!
//! The `MIN_REQUEST_GAP` rate limit is real here and is not bypassed:
//! successive turns wait it out, exactly as a person typing would.

#![cfg(test)]

use std::sync::Arc;

use super::engine::AgentEngine;
use super::models::AgentOutcome;
use crate::bench::fixtures::{self, BenchIndex};
use crate::delivery::models::DeliveryStatus;

struct Turn {
    outcome: AgentOutcome,
    /// The file that actually landed, if the turn started a delivery that the
    /// FSM then carried to completion.
    landed: Option<String>,
}

/// Send one request; if it starts a delivery, walk the FSM to the end.
fn say(index: &BenchIndex, agent: &AgentEngine, request: &str) -> Turn {
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let outcome = agent.handle(request);
    let landed = match &outcome {
        AgentOutcome::Delivering { delivery_id, .. } => {
            for state in [
                DeliveryStatus::CatPickingUp,
                DeliveryStatus::CatCarrying,
                DeliveryStatus::CatGoingToDestination,
                DeliveryStatus::CatDropping,
            ] {
                index
                    .delivery
                    .transition(delivery_id, state, None)
                    .unwrap_or_else(|e| panic!("transition to {} refused: {e}", state.as_str()));
            }
            index.delivery.complete(delivery_id).ok();
            index.delivered().first().cloned()
        }
        _ => None,
    };
    Turn { outcome, landed }
}

fn conversation(tag: &str) -> (BenchIndex, Arc<AgentEngine>) {
    let index = fixtures::build(tag);
    let agent = crate::agent::build_default(index.db.clone(), index.delivery.clone());
    (index, agent)
}

fn options_of(outcome: &AgentOutcome) -> Vec<String> {
    match outcome {
        AgentOutcome::NeedsClarification { options, .. } => options.clone(),
        other => panic!("expected a question, got {other:?}"),
    }
}

/// The shape of the reported bug. Fails on the previous implementation, which
/// searched for a file literally named "DigiPet_Report_Final2.pdf" in a fresh
/// context instead of selecting it from the candidates already on offer.
#[test]
fn answering_a_question_continues_the_same_request() {
    let (index, agent) = conversation("clarify-answer");

    let asked = say(&index, &agent, "get the digipet report");
    let options = options_of(&asked.outcome);
    assert!(
        options.len() > 1,
        "the corpus should make 'the digipet report' ambiguous, got {options:?}"
    );
    assert!(
        options.iter().any(|o| o == "DigiPet_Report_Final2.pdf"),
        "expected DigiPet_Report_Final2.pdf among {options:?}"
    );

    let answered = say(&index, &agent, "DigiPet_Report_Final2.pdf");
    match &answered.outcome {
        AgentOutcome::Delivering { file_name, .. } => {
            assert_eq!(
                file_name, "DigiPet_Report_Final2.pdf",
                "wrong candidate chosen"
            );
        }
        other => panic!("the answer must continue the request, got {other:?}"),
    }

    assert_eq!(
        answered.landed.as_deref(),
        Some("DigiPet_Report_Final2.pdf")
    );
    assert!(
        index.delivered_matches("DigiPet_Report_Final2.pdf"),
        "delivered bytes do not match the source"
    );
    assert_eq!(index.delivered().len(), 1, "exactly one file should land");
    index.cleanup();
}

#[test]
fn a_position_answers_the_question() {
    let (index, agent) = conversation("clarify-position");
    let asked = say(&index, &agent, "get the digipet report");
    let second = options_of(&asked.outcome)[1].clone();

    let answered = say(&index, &agent, "the second one");
    match &answered.outcome {
        AgentOutcome::Delivering { file_name, .. } => assert_eq!(file_name, &second),
        other => panic!("expected a delivery of {second}, got {other:?}"),
    }
    assert_eq!(answered.landed.as_deref(), Some(second.as_str()));
    index.cleanup();
}

#[test]
fn a_distinguishing_word_answers_the_question() {
    let (index, agent) = conversation("clarify-word");
    let asked = say(&index, &agent, "get the digipet report");
    assert!(options_of(&asked.outcome)
        .iter()
        .any(|o| o == "DigiPet_Report_Final2.pdf"));

    let answered = say(&index, &agent, "final2");
    match &answered.outcome {
        AgentOutcome::Delivering { file_name, .. } => {
            assert_eq!(file_name, "DigiPet_Report_Final2.pdf")
        }
        other => panic!("expected the Final2 report, got {other:?}"),
    }
    index.cleanup();
}

/// The safety property: an answer nobody can interpret leaves the question
/// standing and delivers nothing.
#[test]
fn an_uninterpretable_answer_delivers_nothing() {
    let (index, agent) = conversation("clarify-garbage");
    say(&index, &agent, "get the digipet report");

    let answered = say(&index, &agent, "the purple aardvark one");
    match &answered.outcome {
        AgentOutcome::NeedsClarification { options, .. } => {
            assert!(
                options.len() > 1,
                "the question should still list its candidates"
            );
        }
        other => panic!("an unreadable answer must not act, got {other:?}"),
    }
    assert!(
        index.delivered().is_empty(),
        "nothing may be delivered: {:?}",
        index.delivered()
    );

    // And the question is still answerable afterwards.
    let recovered = say(&index, &agent, "DigiPet_Report_Final2.pdf");
    assert!(matches!(recovered.outcome, AgentOutcome::Delivering { .. }));
    index.cleanup();
}

/// An answer that fits several candidates is not an answer.
#[test]
fn an_answer_matching_several_candidates_asks_again() {
    let (index, agent) = conversation("clarify-still-ambiguous");
    say(&index, &agent, "get the digipet report");

    let answered = say(&index, &agent, "report");
    assert!(
        matches!(answered.outcome, AgentOutcome::NeedsClarification { .. }),
        "got {:?}",
        answered.outcome
    );
    assert!(index.delivered().is_empty());
    index.cleanup();
}

/// Changing the subject must work: the next message is a fresh request, not an
/// answer forced through the pending candidate list.
#[test]
fn a_new_request_during_a_question_is_a_new_request() {
    let (index, agent) = conversation("clarify-new-request");
    say(&index, &agent, "get the digipet report");

    let moved_on = say(&index, &agent, "get the shopping list");
    match &moved_on.outcome {
        AgentOutcome::Delivering { file_name, .. } => {
            assert_eq!(file_name, "Shopping_List.txt");
        }
        other => panic!("expected the shopping list, got {other:?}"),
    }
    index.cleanup();
}

/// With nothing pending, ordinary requests behave exactly as before -- no
/// message is quietly reinterpreted as an answer.
#[test]
fn requests_without_a_pending_question_are_independent() {
    let (index, agent) = conversation("clarify-independent");

    let first = say(&index, &agent, "get the shopping list");
    assert!(matches!(first.outcome, AgentOutcome::Delivering { .. }));
    index.clear_delivered();

    // "the second one" with nothing pending is not a file request at all.
    let stray = say(&index, &agent, "the second one");
    assert!(
        !matches!(stray.outcome, AgentOutcome::Delivering { .. }),
        "a stray ordinal must not deliver: {:?}",
        stray.outcome
    );
    assert!(index.delivered().is_empty());
    index.cleanup();
}

/// A clarified `find` reports; it does not silently become a fetch.
#[test]
fn clarifying_a_find_still_only_reports() {
    let (index, agent) = conversation("clarify-find");
    let asked = say(&index, &agent, "find the digipet report");
    if !matches!(asked.outcome, AgentOutcome::NeedsClarification { .. }) {
        index.cleanup();
        return; // corpus did not make this ambiguous; nothing to assert here
    }

    let answered = say(&index, &agent, "DigiPet_Report_Final2.pdf");
    match &answered.outcome {
        AgentOutcome::Responded { message } => {
            assert!(message.contains("DigiPet_Report_Final2.pdf"), "{message}");
        }
        other => panic!("a clarified find must report, not fetch: {other:?}"),
    }
    assert!(index.delivered().is_empty(), "find must deliver nothing");
    index.cleanup();
}

// ------------------------------------------------- exact filename answers
//
// The reported failure was that typing what is on the screen did nothing:
// "Resume.pdf" and "Resume (2).pdf" both came back `clarify -> unclear`. These
// cover the tiers that fixed it, end to end.

/// P1 through the real pipeline: the answer is the filename, verbatim.
#[test]
fn an_exact_filename_answers_the_question() {
    let (index, agent) = conversation("clarify-exact");
    let asked = say(&index, &agent, "get the digipet report");
    let options = options_of(&asked.outcome);
    assert!(
        options.iter().any(|o| o == "DigiPet_Report.pdf"),
        "expected DigiPet_Report.pdf among {options:?}"
    );

    // The plain name, which every other candidate also contains as a prefix.
    let answered = say(&index, &agent, "DigiPet_Report.pdf");
    match &answered.outcome {
        AgentOutcome::Delivering { file_name, .. } => {
            assert_eq!(file_name, "DigiPet_Report.pdf");
        }
        other => panic!("an exact filename must resolve, got {other:?}"),
    }
    assert_eq!(answered.landed.as_deref(), Some("DigiPet_Report.pdf"));
    assert!(index.delivered_matches("DigiPet_Report.pdf"));
    index.cleanup();
}

/// P2: the same name with the extension left off.
#[test]
fn a_filename_without_its_extension_answers_the_question() {
    let (index, agent) = conversation("clarify-stem");
    say(&index, &agent, "get the digipet report");

    let answered = say(&index, &agent, "DigiPet_Report");
    match &answered.outcome {
        AgentOutcome::Delivering { file_name, .. } => {
            assert_eq!(file_name, "DigiPet_Report.pdf");
        }
        other => panic!("a bare stem must resolve, got {other:?}"),
    }
    index.cleanup();
}

/// P3 as a bare digit, which is what someone reading a numbered list types.
#[test]
fn a_bare_number_answers_the_question() {
    let (index, agent) = conversation("clarify-number");
    let asked = say(&index, &agent, "get the digipet report");
    let second = options_of(&asked.outcome)[1].clone();

    let answered = say(&index, &agent, "2");
    match &answered.outcome {
        AgentOutcome::Delivering { file_name, .. } => assert_eq!(file_name, &second),
        other => panic!("expected candidate 2 ({second}), got {other:?}"),
    }
    assert_eq!(answered.landed.as_deref(), Some(second.as_str()));
    index.cleanup();
}

/// The displayed list and the list an answer indexes into must be the same
/// list. They were not: the provider capped options at four while the pending
/// set held ten, so "the fifth one" referred to something invisible.
#[test]
fn every_displayed_candidate_is_answerable_by_its_position() {
    let (index, agent) = conversation("clarify-ordering");
    let asked = say(&index, &agent, "get the digipet report");
    let options = options_of(&asked.outcome);
    assert!(
        options.len() > 4,
        "this corpus should offer more than the old four-option cap, got {}",
        options.len()
    );

    let last_index = options.len();
    let last_name = options[last_index - 1].clone();
    let answered = say(&index, &agent, &last_index.to_string());
    match &answered.outcome {
        AgentOutcome::Delivering { file_name, .. } => {
            assert_eq!(
                file_name, &last_name,
                "position {last_index} must select the {last_index}th displayed candidate"
            );
        }
        other => panic!("expected the last candidate, got {other:?}"),
    }
    index.cleanup();
}

/// An invalid answer keeps the question, and a valid one afterwards still
/// resolves it -- the recovery path, not just the refusal.
#[test]
fn an_invalid_answer_then_a_valid_one_still_delivers() {
    let (index, agent) = conversation("clarify-recover");
    say(&index, &agent, "get the digipet report");

    let bad = say(&index, &agent, "purple aardvark");
    assert!(
        matches!(bad.outcome, AgentOutcome::NeedsClarification { .. }),
        "got {:?}",
        bad.outcome
    );
    assert!(index.delivered().is_empty());

    let good = say(&index, &agent, "DigiPet_Report.pdf");
    match &good.outcome {
        AgentOutcome::Delivering { file_name, .. } => {
            assert_eq!(file_name, "DigiPet_Report.pdf");
        }
        other => panic!("the question should still have been answerable, got {other:?}"),
    }
    index.cleanup();
}

// ------------------------------------------------------- duplicate names

/// The real machine's condition: two files genuinely called `Resume.pdf`.
/// The exact filename is then not an answer, and must not become one.
#[test]
fn a_duplicated_filename_stays_ambiguous_and_shows_its_folder() {
    let (index, agent) = conversation("clarify-dupe");
    index.add_duplicate("Resume.pdf", "Archive");

    let asked = say(&index, &agent, "get my resume");
    let options = options_of(&asked.outcome);
    // The list has to give the user a way to tell them apart.
    let labelled: Vec<&String> = options.iter().filter(|o| o.contains('\u{2014}')).collect();
    assert!(
        labelled.len() >= 2,
        "duplicated names must carry a folder label, got {options:?}"
    );

    let answered = say(&index, &agent, "Resume.pdf");
    assert!(
        matches!(answered.outcome, AgentOutcome::NeedsClarification { .. }),
        "two files are called that; guessing is the bug. Got {:?}",
        answered.outcome
    );
    assert!(
        index.delivered().is_empty(),
        "nothing may be delivered: {:?}",
        index.delivered()
    );
    index.cleanup();
}

/// And the way out: naming the folder resolves it.
#[test]
fn naming_the_folder_resolves_a_duplicated_filename() {
    let (index, agent) = conversation("clarify-dupe-folder");
    index.add_duplicate("Resume.pdf", "Archive");

    say(&index, &agent, "get my resume");
    let answered = say(&index, &agent, "Resume.pdf in Archive");
    match &answered.outcome {
        AgentOutcome::Delivering { file_name, .. } => {
            assert_eq!(file_name, "Resume.pdf");
        }
        other => panic!("the folder should have decided it, got {other:?}"),
    }
    assert_eq!(answered.landed.as_deref(), Some("Resume.pdf"));
    index.cleanup();
}

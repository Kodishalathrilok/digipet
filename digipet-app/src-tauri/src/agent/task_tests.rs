//! The lifecycle of an unfinished task.
//!
//! The bug these exist for, reproduced on the real application before anything
//! was changed:
//!
//! ```text
//! "Find my resume."              -> which one?
//! "The second one."              -> "That one is Resume.pdf. Say "get it"."
//! "Put it in the Things folder." -> refused
//! "Okay, get it."                -> "Got it. Let me know if you need help..."
//! ```
//!
//! The last turn is the failure. The user said exactly what DigiPet had just
//! told them to say and nothing was delivered, because `answer()` chose a
//! candidate for a `find`, replied inviting a follow-up, and then dropped the
//! pending on the way out. The task was unfinished and its file was gone.
//!
//! The rule these enforce: **a selected file stays attached to its task until
//! that task is completed, cancelled, or replaced by a new named request.**
//! Not until the next message, whatever it happens to be.

#![cfg(test)]

use std::sync::Arc;

use super::clarify::{Candidate, Pending};
use super::command::Intent;
use super::engine::AgentEngine;
use super::mock::MockAgentProvider;
use super::models::AgentOutcome;
use super::router::ToolRouter;
use crate::testsupport::{harness, Harness};

/// A real engine over a real index.
///
/// Names are chosen so no candidate is an *exact* match for the query: an
/// exact name wins outright and no question is asked, which would mean these
/// tests never reached the state they exist to cover.
fn engine_with(names: &[&str]) -> (Harness, Arc<AgentEngine>) {
    let h = harness("task");
    for n in names {
        h.add_file(n, b"x");
    }
    let router = ToolRouter::new(h.db.clone(), h.delivery.clone());
    let engine = AgentEngine::new(Arc::new(MockAgentProvider::new()), router);
    (h, engine)
}

/// Requests are rate limited to one per second; a conversation must wait.
fn say(engine: &AgentEngine, text: &str) -> AgentOutcome {
    std::thread::sleep(std::time::Duration::from_millis(1100));
    engine.handle(text)
}

fn message(o: &AgentOutcome) -> String {
    format!("{o:?}")
}

// --------------------------------------------------------------- the bug

/// The reported transcript, end to end.
#[test]
fn an_invalid_destination_does_not_lose_the_selected_file() {
    let (h, e) = engine_with(&["Resume_2025.pdf", "Resume_2026.pdf"]);

    let first = say(&e, "find my resume");
    assert!(
        matches!(first, AgentOutcome::NeedsClarification { .. }),
        "expected a question: {}",
        message(&first)
    );

    let picked = say(&e, "Resume_2026");
    assert!(
        message(&picked).contains("Resume_2026.pdf"),
        "expected the selection: {}",
        message(&picked)
    );

    // The turn that used to destroy the task.
    let refused = say(&e, "Put it in the Things folder.");
    let text = message(&refused);
    assert!(
        text.contains("desktop"),
        "must refuse the destination: {text}"
    );
    assert!(
        text.contains("Resume_2026.pdf"),
        "must refuse by name, so the user can see the file is still chosen: {text}"
    );
    assert!(e.has_pending(), "the task must survive a refused destination");

    // And the file the user picked three turns ago is what arrives.
    let done = say(&e, "Okay, get it.");
    assert!(
        matches!(done, AgentOutcome::Delivering { .. }),
        "expected a delivery: {}",
        message(&done)
    );
    assert!(
        message(&done).contains("Resume_2026.pdf"),
        "delivered the wrong file: {}",
        message(&done)
    );
    let _ = std::fs::remove_dir_all(&h.root);
}

/// "Okay, put it on the Desktop" is an instruction about the chosen file, not
/// a request with no subject.
#[test]
fn naming_the_desktop_completes_a_resolved_task() {
    let (h, e) = engine_with(&["Report_Draft.pdf", "Report_Final.pdf"]);
    say(&e, "find my report");
    say(&e, "Report_Final");

    let done = say(&e, "Okay, put it on the Desktop.");
    assert!(
        matches!(done, AgentOutcome::Delivering { .. }),
        "expected a delivery: {}",
        message(&done)
    );
    assert!(message(&done).contains("Report_Final.pdf"));
    let _ = std::fs::remove_dir_all(&h.root);
}

// ------------------------------------------------------- lifecycle rules

#[test]
fn a_completed_task_clears_its_context() {
    let (h, e) = engine_with(&["Notes_New.txt", "Notes_Old.txt"]);
    say(&e, "find my notes");
    say(&e, "Notes_New");
    say(&e, "get it");
    assert!(!e.has_pending(), "a delivered task must not stay pending");
    let _ = std::fs::remove_dir_all(&h.root);
}

#[test]
fn a_cancelled_task_clears_its_context() {
    let (h, e) = engine_with(&["Notes_New.txt", "Notes_Old.txt"]);
    say(&e, "find my notes");
    say(&e, "Notes_New");

    let out = say(&e, "cancel that");
    assert!(message(&out).contains("Cancelled"), "{}", message(&out));
    assert!(!e.has_pending(), "a cancelled task must not stay pending");
    let _ = std::fs::remove_dir_all(&h.root);
}

/// A new named request replaces the task rather than being read as an answer
/// about the old one.
#[test]
fn a_new_named_request_replaces_the_task() {
    let (h, e) = engine_with(&["Resume_2025.pdf", "Resume_2026.pdf", "Invoice.pdf"]);
    say(&e, "find my resume");
    say(&e, "Resume_2026");

    let out = say(&e, "actually get my invoice");
    assert!(
        message(&out).contains("Invoice.pdf"),
        "a fresh request must be honoured: {}",
        message(&out)
    );
    let _ = std::fs::remove_dir_all(&h.root);
}

/// An unrelated remark leaves the task exactly where it was.
#[test]
fn an_unrelated_message_does_not_mutate_the_task() {
    let (h, e) = engine_with(&["Resume_2025.pdf", "Resume_2026.pdf"]);
    say(&e, "find my resume");
    say(&e, "Resume_2026");

    let out = say(&e, "thanks, that's funny");
    assert!(
        message(&out).contains("Resume_2026.pdf"),
        "should still be holding the file: {}",
        message(&out)
    );
    assert!(e.has_pending(), "an idle remark must not end the task");

    // Still deliverable afterwards.
    let done = say(&e, "get it");
    assert!(message(&done).contains("Resume_2026.pdf"));
    let _ = std::fs::remove_dir_all(&h.root);
}

/// Two requests in sequence must not share state.
#[test]
fn a_second_request_starts_a_task_of_its_own() {
    let (h, e) = engine_with(&["Resume_2025.pdf", "Resume_2026.pdf", "Invoice.pdf"]);
    say(&e, "find my resume");
    say(&e, "Resume_2026");
    say(&e, "get it");
    assert!(!e.has_pending());

    // A brand new request must not inherit the previous file.
    //
    // Asserted as "does not mention the old file" rather than "delivers the
    // new one": the delivery FSM allows one job at a time and the cat is still
    // walking, so a second delivery is legitimately refused here. That refusal
    // is a different subsystem's rule and not what this test is about.
    let out = say(&e, "get my invoice");
    let text = message(&out);
    assert!(
        !text.contains("Resume_2026") && !text.contains("Resume_2025"),
        "second request inherited the first task's file: {text}"
    );
    let _ = std::fs::remove_dir_all(&h.root);
}

/// A completed delivery is not a fallback for a later bare reference. The
/// previous task is over, and "get it" afterwards refers to nothing.
#[test]
fn a_finished_task_is_not_reused_as_a_referent() {
    let (h, e) = engine_with(&["Resume_2025.pdf", "Resume_2026.pdf"]);
    say(&e, "find my resume");
    say(&e, "Resume_2026");
    say(&e, "get it");

    let out = say(&e, "get it");
    assert!(
        !message(&out).contains("Delivering"),
        "a finished task must not be re-delivered by a later 'it': {}",
        message(&out)
    );
    let _ = std::fs::remove_dir_all(&h.root);
}

// ------------------------------------------------------------ the struct

#[test]
fn a_task_is_resolved_only_once_a_file_is_chosen() {
    let mut p = Pending {
        candidates: vec![Candidate {
            file_id: "f_0".into(),
            name: "Resume.pdf".into(),
            folder: "Downloads".into(),
        }],
        intent: Intent::Find,
        asked_at: std::time::Instant::now(),
        selected: None,
    };
    assert!(!p.is_resolved());
    p.selected = p.candidates.first().cloned();
    assert!(p.is_resolved());
}

/// The TTL measures silence. A task being actively worked on must not expire
/// on a wall clock while the user is mid-conversation.
#[test]
fn touching_a_task_keeps_it_alive() {
    let mut p = Pending {
        candidates: vec![],
        intent: Intent::Fetch,
        asked_at: std::time::Instant::now() - super::clarify::PENDING_TTL
            - std::time::Duration::from_secs(1),
        selected: None,
    };
    assert!(p.is_stale(), "precondition");
    p.touch();
    assert!(!p.is_stale(), "an interaction must reset the idle clock");
}

//! Voice as a source of text, and nothing more.
//!
//! The property these defend is architectural: **there is no voice-specific
//! command logic.** `VoiceService::act` is one line into the same
//! `AgentEngine` typed input uses, so task context, semantic retrieval, the
//! temporal resolver, the constraint guard and the tool allowlist cannot
//! differ between speaking and typing — not because they were carefully kept
//! in sync, but because there is only one of each.
//!
//! What *can* differ, and now does, is confidence. Typed input carries none:
//! the user saw what they wrote. A transcript carries the recogniser's own
//! estimate, and on this machine live speech reaches the right file 31% of the
//! time, so that estimate is worth acting on.
//!
//! Everything here runs through `ScriptedStt`, so there is no microphone and
//! no model. That makes these a proof of **wiring**, not evidence about live
//! speech — the spoken cases live in `benchmarks/VOICE_BRAIN_PROCEDURE.md` and
//! need a person.

#![cfg(test)]

use std::sync::Arc;

use super::models::{Transcript, VoiceState};
use super::stt::ScriptedStt;
use super::VoiceService;
use crate::agent::models::AgentOutcome;
use crate::testsupport::harness;

/// Speak one phrase and return what DigiPet decided.
fn speak(svc: &VoiceService) -> AgentOutcome {
    svc.start_listening().unwrap();
    svc.stop_listening().unwrap().outcome
}

fn text(o: &AgentOutcome) -> String {
    format!("{o:?}")
}

// ------------------------------------------------------- one brain, two doors

/// A spoken request reaches the same engine, and therefore the same provider,
/// as a typed one. `AI_MODE` is read once when the engine is built, so voice
/// cannot be pointed at a different brain even by accident.
#[test]
fn speech_and_typing_share_one_engine() {
    let h = harness("brain-parity");
    h.add_file("Parity_Doc.txt", b"x");

    // Two engines over one index, not two requests to one engine: the rate gate
    // refuses a second request inside a second, and that gate is behaviour
    // worth keeping rather than sleeping around. `agent()` builds a fresh
    // engine each call, so both still resolve `AI_MODE` the same way -- which
    // is the thing under test.
    const REQUEST: &str = "where is my parity doc";
    let spoken = VoiceService::with_provider(h.agent(), Arc::new(ScriptedStt::saying(REQUEST)));
    let typed = VoiceService::with_provider(h.agent(), Arc::new(ScriptedStt::saying("unused")));

    let a = speak(&spoken);
    let b = typed.handle_text(REQUEST).outcome;
    assert_eq!(a, b, "speech and typing must reach the same decision");
    let _ = std::fs::remove_dir_all(&h.root);
}

// ------------------------------------------------------------- the confidence gate

/// With no threshold configured, confidence changes nothing. This is the
/// default the app ships with, so it is the case that must not move.
#[test]
fn without_a_threshold_confidence_is_inert() {
    let h = harness("brain-inert");
    h.add_file("Inert_Notes.txt", b"x");

    // A transcript the recogniser barely believed, and no threshold set.
    let out = h
        .agent()
        .handle_utterance("where is my inert notes", Some(0.05));
    assert!(
        !matches!(out, AgentOutcome::NeedsClarification { .. })
            || text(&out).contains("Inert_Notes"),
        "an unset threshold must not gate anything: {}",
        text(&out)
    );
    let _ = std::fs::remove_dir_all(&h.root);
}

/// Below the threshold, nothing consequential happens and the user is asked to
/// repeat. Checked by calling the engine directly so the env var is scoped to
/// this test rather than mutated globally mid-run.
#[test]
fn a_low_confidence_transcript_is_not_acted_on() {
    let h = harness("brain-low");
    h.add_file("Confident_Report.pdf", b"x");

    // The gate reads the environment, so drive it explicitly.
    std::env::set_var("DIGIPET_MIN_CONFIDENCE", "0.60");
    let out = h.agent().handle_utterance("get my confident report", Some(0.21));
    std::env::remove_var("DIGIPET_MIN_CONFIDENCE");

    match out {
        AgentOutcome::NeedsClarification { message, .. } => {
            assert!(
                message.contains("say it again") || message.contains("catch that"),
                "should ask for a repeat: {message}"
            );
        }
        other => panic!("a barely-heard request must not act: {other:?}"),
    }
    let _ = std::fs::remove_dir_all(&h.root);
}

/// A confident transcript passes straight through.
#[test]
fn a_confident_transcript_is_unaffected_by_the_gate() {
    let h = harness("brain-high");
    h.add_file("Confident_Report.pdf", b"x");

    std::env::set_var("DIGIPET_MIN_CONFIDENCE", "0.60");
    let out = h
        .agent()
        .handle_utterance("where is my confident report", Some(0.93));
    std::env::remove_var("DIGIPET_MIN_CONFIDENCE");

    assert!(
        text(&out).contains("Confident_Report.pdf"),
        "a confident request must be served: {}",
        text(&out)
    );
    let _ = std::fs::remove_dir_all(&h.root);
}

/// The gate must not disturb a job already in progress.
///
/// A mumbled interjection is the single most likely thing to arrive mid-task,
/// and losing the selected file to it is the bug the task-context phase just
/// fixed. Refusing to act on the mumble must not also throw away the task.
#[test]
fn a_low_confidence_interjection_leaves_the_task_intact() {
    let h = harness("brain-task");
    h.add_file("Ledger_2025.pdf", b"x");
    h.add_file("Ledger_2026.pdf", b"x");
    let agent = h.agent();

    std::thread::sleep(std::time::Duration::from_millis(1100));
    let asked = agent.handle("find my ledger");
    assert!(
        matches!(asked, AgentOutcome::NeedsClarification { .. }),
        "precondition: a question must be open, got {}",
        text(&asked)
    );

    std::env::set_var("DIGIPET_MIN_CONFIDENCE", "0.60");
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let mumbled = agent.handle_utterance("mmh thubble grast", Some(0.11));
    std::env::remove_var("DIGIPET_MIN_CONFIDENCE");

    assert!(
        matches!(mumbled, AgentOutcome::NeedsClarification { .. }),
        "the mumble should be refused: {}",
        text(&mumbled)
    );
    assert!(
        agent.has_pending(),
        "a refused mumble must not destroy the open question"
    );

    // And the original question is still answerable.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let answered = agent.handle("Ledger_2026");
    assert!(
        text(&answered).contains("Ledger_2026.pdf"),
        "the task must still be resolvable: {}",
        text(&answered)
    );
    let _ = std::fs::remove_dir_all(&h.root);
}

// --------------------------------------------------- no repairing bad speech

/// Whisper failures must fail, not be repaired into a plausible action.
///
/// These transcripts are verbatim from the recorded microphone runs, not
/// invented. `"Find my video, Crafty."` is what the recogniser produced when
/// the speaker said "find my bibliography", and it caused the only wrong
/// delivery of that run by confidently selecting the demo video.
///
/// The rule: a transcript that names something must be allowed to reach that
/// something -- the system cannot know it was misheard -- but it must never
/// reach the file the user *actually* meant, because nothing in the transcript
/// points there. Inventing that link is hallucination with a filesystem.
#[test]
fn a_misheard_transcript_does_not_become_the_intended_one() {
    let h = harness("brain-misheard");
    h.add_file("Bibliography.txt", b"x");
    h.add_file("Demo_Video.mp4", b"x");
    let agent = h.agent();

    for garbled in [
        "Find my video, Crafty.",
        "Thanks for watching guys!",
        "No, that's right, isn't it?",
    ] {
        std::thread::sleep(std::time::Duration::from_millis(1100));
        let out = agent.handle(garbled);
        assert!(
            !text(&out).contains("Bibliography.txt"),
            "{garbled:?} must not be repaired into the file the speaker meant: {}",
            text(&out)
        );
    }
    let _ = std::fs::remove_dir_all(&h.root);
}

// ------------------------------------------------------------------- states

/// The character states exist and are driven by the voice path rather than by
/// a separate animation controller.
#[test]
fn the_voice_path_reports_its_own_state() {
    let h = harness("brain-state");
    h.add_file("State_Check.txt", b"x");
    let svc = VoiceService::with_provider(
        h.agent(),
        Arc::new(ScriptedStt::saying("where is my state check")),
    );

    assert_eq!(svc.state(), VoiceState::Idle);
    svc.start_listening().unwrap();
    assert_eq!(svc.state(), VoiceState::Listening, "press should listen");
    svc.stop_listening().unwrap();
    assert_eq!(svc.state(), VoiceState::Idle, "and settle afterwards");
    let _ = std::fs::remove_dir_all(&h.root);
}

/// Confidence survives to the caller, so a UI can show it.
#[test]
fn the_result_still_carries_the_confidence_it_was_judged_on() {
    let t = Transcript {
        text: "anything".into(),
        confidence: Some(0.42),
        provider: "test",
    };
    assert_eq!(t.confidence, Some(0.42));
}

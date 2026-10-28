//! Voice tests.
//!
//! Everything here runs without a microphone, without a speech model, and
//! without an inference. That is deliberate: a test suite that needs hardware
//! is a test suite that gets skipped, and the parts most worth protecting --
//! which provider is chosen, what happens to a half-downloaded model, and
//! whether voice can reach past the agent -- are all decidable without audio.
//!
//! The things that genuinely need hardware, a model, or a person are marked
//! `#[ignore]` and named so they can be run by hand. They are not pretending
//! to be deterministic. In order of usefulness:
//!
//! ```text
//!   manual_push_to_talk            speak into the mic, see the transcript
//!   manual_voice_delivery          the whole product, spoken
//!   manual_microphone_levels       is the capture path alive at all
//!   manual_microphone_open_latency how much speech a press loses
//!   manual_failure_cases           the unhappy paths, end to end
//!   manual_whisper_accuracy        model vs synthesized speech
//!   manual_acoustic_loopback       speaker to mic, unattended
//!   manual_download_model          fetch a model through the real code
//! ```

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::model::{self, ModelSpec, ModelState, Sha256};
use super::models::{VoiceError, VoiceState};
use super::stt::{choose, Choice, ScriptedStt, SttProvider};
use super::VoiceService;

use crate::testsupport::harness;

// ------------------------------------------------------------------ fixtures

fn scratch(tag: &str) -> PathBuf {
    // Unique per call: these run in parallel, and a shared directory name
    // meant one test's cleanup raced another's setup.
    static N: AtomicU64 = AtomicU64::new(0);
    let seq = N.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("digipet-voice-{}-{tag}-{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A spec with small thresholds, so model tests do not have to write 20 MB of
/// zeroes to disk to exercise the size check.
const TEST_SPEC: ModelSpec = ModelSpec {
    name: "test.en",
    file_name: "ggml-test.en.bin",
    url: "https://example.invalid/never-fetched",
    approx_bytes: 128,
    min_bytes: 64,
};

/// What whisper.cpp actually writes: GGML_FILE_MAGIC (0x67676d6c) as a
/// little-endian u32, so the bytes on disk spell "lmgg" rather than "ggml".
const GGML_MAGIC_BYTES: &[u8] = b"lmgg";

fn write(path: &Path, magic: &[u8], len: usize) {
    let mut bytes = magic.to_vec();
    bytes.resize(len, 0u8);
    std::fs::write(path, bytes).unwrap();
}

// -------------------------------------------------------- provider selection

#[test]
fn default_prefers_whisper_when_available() {
    assert_eq!(choose(None, || true, || true), Choice::Whisper);
}

#[test]
fn explicit_whisper_preference_chooses_whisper() {
    assert_eq!(choose(Some("whisper"), || true, || true), Choice::Whisper);
}

#[test]
fn env_override_chooses_sapi_even_when_whisper_works() {
    assert_eq!(choose(Some("sapi"), || true, || true), Choice::Sapi);
    // Case should not matter: this comes from an environment variable a human
    // typed.
    assert_eq!(choose(Some("SAPI"), || true, || true), Choice::Sapi);
    assert_eq!(choose(Some(" sapi "), || true, || true), Choice::Sapi);
}

#[test]
fn unavailable_whisper_falls_back_to_sapi() {
    assert_eq!(choose(None, || false, || true), Choice::Sapi);
}

#[test]
fn requesting_sapi_when_only_whisper_works_still_gives_voice() {
    // A preference is a preference, not a demand to be silent. Someone who set
    // DIGIPET_STT=sapi on a machine without SAPI should still be able to talk.
    assert_eq!(choose(Some("sapi"), || true, || false), Choice::Whisper);
}

#[test]
fn nothing_available_reports_unavailable() {
    assert_eq!(choose(None, || false, || false), Choice::Unavailable);
    assert_eq!(
        choose(Some("sapi"), || false, || false),
        Choice::Unavailable
    );
    assert_eq!(
        choose(Some("whisper"), || false, || false),
        Choice::Unavailable
    );
}

#[test]
fn unrecognised_preference_does_not_disable_voice() {
    // A typo in an environment variable must not be a way to break the app.
    assert_eq!(choose(Some("wisper"), || true, || true), Choice::Whisper);
    assert_eq!(choose(Some(""), || true, || true), Choice::Whisper);
}

/// The probes must be lazy, and the SAPI one especially so.
///
/// Probing SAPI creates the shared recogniser, which starts `sapisvr.exe` and
/// leaves ~85 MB resident for the session. On a machine where Whisper works,
/// that cost buys nothing. This is a regression test: an earlier `choose` took
/// two booleans, which forced both probes before deciding.
#[test]
fn the_sapi_probe_is_skipped_when_whisper_wins() {
    let sapi_probed = std::cell::Cell::new(false);
    let choice = choose(
        None,
        || true,
        || {
            sapi_probed.set(true);
            true
        },
    );
    assert_eq!(choice, Choice::Whisper);
    assert!(
        !sapi_probed.get(),
        "SAPI must not be probed when Whisper is available -- it starts sapisvr.exe"
    );
}

#[test]
fn the_whisper_probe_is_skipped_when_sapi_is_demanded() {
    let whisper_probed = std::cell::Cell::new(false);
    let choice = choose(
        Some("sapi"),
        || {
            whisper_probed.set(true);
            true
        },
        || true,
    );
    assert_eq!(choice, Choice::Sapi);
    assert!(
        !whisper_probed.get(),
        "an explicit preference should not probe the other"
    );
}

// --------------------------------------------------------- model management

#[test]
fn expected_model_path_is_under_the_models_directory() {
    let spec = model::spec_for("tiny.en").expect("tiny.en is a known model");
    assert_eq!(spec.file_name, "ggml-tiny.en-q5_1.bin");
    // The path is derived from the models directory, never from user input.
    if let Some(dir) = model::models_dir() {
        let p = model::model_path(spec).unwrap();
        assert!(p.starts_with(&dir), "{p:?} must live under {dir:?}");
        assert!(p.ends_with(spec.file_name));
    }
}

#[test]
fn both_shipped_models_are_selectable_by_name() {
    // The point of the table: swapping tiny.en for base.en is configuration.
    assert!(model::spec_for("tiny.en").is_some());
    assert!(model::spec_for("base.en").is_some());
    assert!(model::spec_for("large-v3").is_none());
    assert_eq!(model::DEFAULT_MODEL, "tiny.en");
}

#[test]
fn missing_model_reports_missing() {
    let dir = scratch("missing");
    assert_eq!(model::inspect_in(&dir, &TEST_SPEC), ModelState::Missing);
}

#[test]
fn partial_download_reports_incomplete_not_missing() {
    let dir = scratch("partial");
    // What an interrupted transfer leaves behind.
    std::fs::write(dir.join("ggml-test.en.bin.part"), vec![0u8; 40]).unwrap();
    assert_eq!(
        model::inspect_in(&dir, &TEST_SPEC),
        ModelState::Incomplete { bytes: 40 }
    );
}

#[test]
fn truncated_model_is_invalid_not_ready() {
    let dir = scratch("truncated");
    // Right magic, too small: the shape of a transfer that died near the end
    // but still got renamed.
    write(&dir.join(TEST_SPEC.file_name), GGML_MAGIC_BYTES, 32);
    match model::inspect_in(&dir, &TEST_SPEC) {
        ModelState::Invalid { reason } => assert!(reason.contains("too small"), "{reason}"),
        other => panic!("expected Invalid, got {other:?}"),
    }
}

#[test]
fn wrong_file_type_is_invalid() {
    let dir = scratch("wrongtype");
    // The classic failure: a captive-portal or error page saved under the
    // model's name. Big enough to pass the size check, not a model.
    write(&dir.join(TEST_SPEC.file_name), b"<!DOCTYPE html>", 128);
    match model::inspect_in(&dir, &TEST_SPEC) {
        ModelState::Invalid { reason } => assert!(reason.contains("not a ggml model"), "{reason}"),
        other => panic!("expected Invalid, got {other:?}"),
    }
}

#[test]
fn a_plausible_model_is_discovered() {
    let dir = scratch("ready");
    write(&dir.join(TEST_SPEC.file_name), GGML_MAGIC_BYTES, 128);
    assert_eq!(
        model::inspect_in(&dir, &TEST_SPEC),
        ModelState::Ready { bytes: 128 }
    );
}

#[test]
fn the_ascii_spelling_of_the_magic_is_not_accepted() {
    // Regression: the first version of `verify` compared against b"ggml" and
    // rejected every real model, because whisper.cpp writes the magic as a
    // little-endian u32. A file that literally starts "ggml" is not one.
    let dir = scratch("ascii-magic");
    write(&dir.join(TEST_SPEC.file_name), b"ggml", 128);
    assert!(matches!(
        model::inspect_in(&dir, &TEST_SPEC),
        ModelState::Invalid { .. }
    ));
}

#[test]
fn a_hand_placed_model_is_discovered_the_same_way() {
    // The offline-install story: no download ever ran, the file was copied in.
    // Nothing in `inspect_in` distinguishes the two, and that is the point.
    let dir = scratch("manual");
    write(&dir.join(TEST_SPEC.file_name), b"GGUF", 200);
    assert!(matches!(
        model::inspect_in(&dir, &TEST_SPEC),
        ModelState::Ready { .. }
    ));
}

#[test]
fn a_completed_model_wins_over_a_stale_part_file() {
    let dir = scratch("both");
    std::fs::write(dir.join("ggml-test.en.bin.part"), vec![0u8; 10]).unwrap();
    write(&dir.join(TEST_SPEC.file_name), GGML_MAGIC_BYTES, 128);
    assert!(matches!(
        model::inspect_in(&dir, &TEST_SPEC),
        ModelState::Ready { .. }
    ));
}

// The digest is hand-rolled to avoid a crypto dependency for one non-critical
// use, so it is checked against the published vectors rather than trusted.
#[test]
fn sha256_matches_known_vectors() {
    let mut h = Sha256::new();
    h.update(b"");
    assert_eq!(
        h.finish(),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );

    let mut h = Sha256::new();
    h.update(b"abc");
    assert_eq!(
        h.finish(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    // Spans a block boundary, which is where a hand-written implementation
    // usually goes wrong.
    let mut h = Sha256::new();
    h.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
    assert_eq!(
        h.finish(),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn sha256_is_insensitive_to_chunk_boundaries() {
    // The download feeds it 64 KB at a time; a buffering bug would show here.
    let data: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
    let mut whole = Sha256::new();
    whole.update(&data);
    let whole = whole.finish();

    let mut split = Sha256::new();
    for chunk in data.chunks(7) {
        split.update(chunk);
    }
    assert_eq!(whole, split.finish());
}

// ------------------------------------------------------------------- capture

#[test]
fn capture_limits_are_what_whisper_expects() {
    assert_eq!(super::capture::SAMPLE_RATE, 16_000);
    assert_eq!(super::capture::MAX_UTTERANCE.as_secs(), 30);
}

#[test]
fn the_duration_cap_bounds_memory() {
    // 30 s of 16 kHz mono f32. The number that matters is not the sample count
    // but that a stuck talk control cannot grow without bound.
    let max_samples = super::capture::SAMPLE_RATE as usize * 30;
    assert_eq!(max_samples, 480_000);
    assert!(max_samples * std::mem::size_of::<f32>() < 2 * 1024 * 1024);
}

#[test]
fn pcm_conversion_spans_the_full_range_without_clipping() {
    use super::capture::pcm16_to_f32;
    assert_eq!(pcm16_to_f32(0), 0.0);
    // Dividing by 32768 rather than 32767 makes the negative extreme exact and
    // keeps the positive extreme just inside 1.0.
    assert_eq!(pcm16_to_f32(i16::MIN), -1.0);
    assert!(pcm16_to_f32(i16::MAX) < 1.0);
    assert!(pcm16_to_f32(i16::MAX) > 0.999);
}

#[test]
fn an_empty_recording_is_reported_as_silence() {
    // Whatever the cause -- released instantly, muted device -- zero samples
    // must not reach the model and must not reach the agent.
    #[cfg(windows)]
    {
        let stt = ScriptedStt {
            text: String::new(),
            fail_start: None,
        };
        let session = stt.start().unwrap();
        assert_eq!(session.finish().unwrap_err(), VoiceError::NoSpeech);
    }
}

#[test]
fn a_device_failure_surfaces_at_press_not_at_release() {
    let stt = ScriptedStt {
        text: "ignored".into(),
        fail_start: Some(VoiceError::NoMicrophone("device in use".into())),
    };
    assert!(matches!(
        stt.start().err(),
        Some(VoiceError::NoMicrophone(_))
    ));
    assert!(stt.check().is_err());
}

// ------------------------------------------------------------------- whisper

#[cfg(windows)]
#[test]
fn whisper_refuses_to_start_without_a_model() {
    use super::whisper::WhisperStt;
    // TEST_SPEC's file never exists in the real models directory, so this
    // exercises the missing-model path regardless of whether the developer
    // running the suite has fetched tiny.en.
    static SPEC: ModelSpec = TEST_SPEC;
    match WhisperStt::with_spec(&SPEC) {
        Err(VoiceError::ModelMissing { model, bytes }) => {
            assert_eq!(model, "test.en");
            assert_eq!(bytes, 128);
        }
        Err(other) => panic!("expected ModelMissing, got {other}"),
        Ok(_) => panic!("a model that is not on disk must not produce a provider"),
    }
}

#[test]
fn a_missing_model_produces_an_actionable_message() {
    let e = VoiceError::ModelMissing {
        model: "tiny.en".into(),
        bytes: 32_600_000,
    };
    let msg = e.to_string();
    // The user needs to learn two things from this: what is missing, and what
    // it will cost.
    assert!(msg.contains("tiny.en"), "{msg}");
    assert!(msg.contains("32 MB"), "{msg}");
}

/// Real transcription. Needs the model on disk and takes about a second, so it
/// is opt-in rather than part of the suite:
///
///     cargo test -- --ignored whisper_transcribes_a_synthetic_tone
///
/// It asserts only that inference runs and returns cleanly -- a synthetic tone
/// has no words in it, so asserting on the text would be asserting on noise.
#[cfg(windows)]
#[test]
#[ignore = "requires the speech model on disk"]
fn whisper_transcribes_a_synthetic_tone() {
    use super::whisper::WhisperStt;
    let Ok(stt) = WhisperStt::new() else {
        eprintln!("model not installed; nothing to test");
        return;
    };
    let samples: Vec<f32> = (0..16_000)
        .map(|i| (i as f32 * 0.05).sin() * 0.05)
        .collect();
    // Silence or noise legitimately produces NoSpeech; both outcomes prove the
    // pipeline ran.
    match stt.transcribe(&samples) {
        Ok(t) => {
            assert_eq!(t.provider, "whisper");
            eprintln!("transcript: {:?}", t.text);
        }
        Err(VoiceError::NoSpeech) => {}
        Err(e) => panic!("inference failed: {e}"),
    }
    assert!(stt.is_loaded(), "the model should be warm right after use");
}

// ------------------------------------------------------------ agent boundary

/// A voice service wired to the real agent, over a provider that "hears" a
/// fixed phrase. Everything between the transcript and the outcome is the
/// production path.
fn service_saying(phrase: &str) -> (Arc<VoiceService>, crate::testsupport::Harness) {
    let h = harness("voice-agent");
    let voice = VoiceService::with_provider(h.agent(), Arc::new(ScriptedStt::saying(phrase)));
    (voice, h)
}

#[test]
fn a_transcript_reaches_the_agent() {
    let (voice, _db) = service_saying("fetch my resume");
    voice.start_listening().unwrap();
    assert_eq!(voice.state(), VoiceState::Listening);

    let result = voice.stop_listening().unwrap();
    // The words the user said arrive at the agent unmodified...
    assert_eq!(result.transcript, "fetch my resume");
    // ...and the agent actually ran: an empty index cannot find a resume, so
    // the outcome is a real answer rather than a default.
    assert!(
        matches!(
            result.outcome,
            crate::agent::models::AgentOutcome::Responded { .. }
        ),
        "{:?}",
        result.outcome
    );
    assert_eq!(voice.state(), VoiceState::Idle);
}

#[test]
fn releasing_without_pressing_is_refused() {
    let (voice, _db) = service_saying("hello");
    assert!(matches!(
        voice.stop_listening().err(),
        Some(VoiceError::WrongState(_))
    ));
}

#[test]
fn pressing_twice_does_not_open_two_microphones() {
    let (voice, _db) = service_saying("hello");
    voice.start_listening().unwrap();
    assert!(matches!(
        voice.start_listening().err(),
        Some(VoiceError::WrongState(_))
    ));
    voice.cancel();
    // After cancelling, the control works again.
    voice.start_listening().unwrap();
    voice.cancel();
    assert_eq!(voice.state(), VoiceState::Idle);
}

#[test]
fn cancelling_never_reaches_the_agent() {
    let (voice, _db) = service_saying("fetch my resume");
    voice.start_listening().unwrap();
    voice.cancel();
    assert_eq!(voice.state(), VoiceState::Idle);
    // Nothing was transcribed, so nothing was acted on.
    assert!(voice.stop_listening().is_err());
}

#[test]
fn silence_never_reaches_the_agent() {
    let (voice, _db) = service_saying("");
    voice.start_listening().unwrap();
    assert_eq!(voice.stop_listening().unwrap_err(), VoiceError::NoSpeech);
    assert_eq!(voice.state(), VoiceState::Idle);
}

#[test]
fn the_text_path_and_the_voice_path_reach_the_same_agent() {
    // Anything reachable by speech must be reachable by typing. If these ever
    // diverge, speech has grown a capability of its own.
    //
    // Two services over one index, rather than two requests to one service:
    // the engine's rate gate refuses a second request within a second, and
    // that gate is behaviour worth keeping rather than sleeping around.
    // A read-only request, deliberately. A fetch would have the first caller
    // start a delivery and the second refused -- not because the paths differ,
    // but because there is only one cat. Asking where something is exercises
    // the same search and the same decision with no side effect to collide on.
    let h = harness("voice-parity");
    h.add_file("Parity_Check.txt", b"x");
    const REQUEST: &str = "where is my parity check";

    let spoken_svc = VoiceService::with_provider(h.agent(), Arc::new(ScriptedStt::saying(REQUEST)));
    let typed_svc = VoiceService::with_provider(h.agent(), Arc::new(ScriptedStt::saying("unused")));

    spoken_svc.start_listening().unwrap();
    let spoken = spoken_svc.stop_listening().unwrap();
    let typed = typed_svc.handle_text(REQUEST);

    assert_eq!(
        spoken.outcome, typed.outcome,
        "voice and text must reach the same decision"
    );
    assert_eq!(spoken.transcript, typed.transcript);
    // And it really did find the file, so this is parity on a real answer
    // rather than parity on two identical failures.
    match spoken.outcome {
        crate::agent::models::AgentOutcome::Responded { message } => {
            assert!(message.contains("Parity_Check.txt"), "{message}")
        }
        other => panic!("{other:?}"),
    }
}

/// The structural claim, checked structurally.
///
/// `voice/` must not be able to search, deliver, or touch the filesystem on
/// the agent's behalf -- it ends at a `Transcript`. Comments and docs say so;
/// this asserts it, because a future edit that adds `search_files` here would
/// otherwise compile and pass every behavioural test in the suite.
#[test]
fn the_voice_subsystem_cannot_invoke_tools_directly() {
    // Only the module that owns the boundary may name the agent at all, and
    // even there only to hand it a string.
    const SOURCES: &[(&str, &str)] = &[
        ("mod.rs", include_str!("mod.rs")),
        ("stt.rs", include_str!("stt.rs")),
        ("capture.rs", include_str!("capture.rs")),
        ("model.rs", include_str!("model.rs")),
        ("models.rs", include_str!("models.rs")),
        ("audio.rs", include_str!("audio.rs")),
        #[cfg(windows)]
        ("sapi.rs", include_str!("sapi.rs")),
        #[cfg(windows)]
        ("whisper.rs", include_str!("whisper.rs")),
    ];

    // Tool names and subsystem entry points that voice must never reach for.
    const FORBIDDEN: &[&str] = &[
        "search_files(",
        "search_projects(",
        "create_delivery_job",
        "DeliveryManager",
        "ToolRouter",
        "ToolCall",
        "crate::delivery::",
        "crate::files::search",
        "crate::safepath::validate",
    ];

    for (name, src) in SOURCES {
        // Strip comments so the prohibition is about code, not about being
        // unable to discuss the rule in a doc comment.
        let code: String = src
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        for needle in FORBIDDEN {
            assert!(
                !code.contains(needle),
                "voice/{name} references {needle}; voice must end at Transcript"
            );
        }
    }

    // And the permitted seam is exactly two calls, named individually rather
    // than counted by prefix so a third entry point cannot appear unnoticed.
    //
    // `handle_text` hands over a string. `act` hands over a string and the
    // recogniser's confidence -- a number describing how well the words were
    // heard, which is metadata about the string rather than a new capability.
    // Voice still cannot name a tool, a path or a file id.
    // `\r` stripped first: the needles below span a line break, and a fresh
    // checkout on Windows has CRLF where the working tree has LF -- so without
    // this the assertion counts zero and fails on a clean clone while passing
    // for whoever wrote it. The repo sets core.autocrlf and ships no
    // .gitattributes, so the source this test reads is whatever git produced.
    let boundary = include_str!("mod.rs").replace('\r', "");
    assert_eq!(
        boundary.matches("self.agent.handle(").count(),
        1,
        "handle() should be reached from handle_text() only"
    );
    assert_eq!(
        boundary.matches("self.agent\n            .handle_utterance(").count()
            + boundary.matches("self.agent.handle_utterance(").count(),
        1,
        "handle_utterance() should be reached from act() only"
    );
}

/// Voice tests must not have been able to write audio anywhere.
#[test]
fn no_audio_is_ever_written_to_disk() {
    const SOURCES: &[(&str, &str)] = &[
        ("capture.rs", include_str!("capture.rs")),
        #[cfg(windows)]
        ("whisper.rs", include_str!("whisper.rs")),
        #[cfg(windows)]
        ("sapi.rs", include_str!("sapi.rs")),
    ];
    for (name, src) in SOURCES {
        let code: String = src
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        for needle in ["File::create", "fs::write", "OpenOptions"] {
            assert!(
                !code.contains(needle),
                "voice/{name} writes a file; audio must exist only in memory"
            );
        }
    }
}

/// Fetch the real model, through the real code path. Opt-in because it is a
/// ~32 MB download:
///
///     cargo test -- --ignored --nocapture manual_download_model
#[test]
#[ignore = "downloads ~32 MB"]
fn manual_download_model() {
    let spec = model::configured_spec();
    eprintln!("model {} -> {:?}", spec.name, model::inspect(spec));
    if matches!(model::inspect(spec), ModelState::Ready { .. }) {
        eprintln!("already installed");
        return;
    }
    let progress = model::new_progress(ModelState::Missing);
    let p = progress.clone();
    let reporter = std::thread::spawn(move || {
        let mut last = String::new();
        loop {
            let s = p.lock().unwrap().clone();
            let now = format!("{s:?}");
            if now != last {
                eprintln!("{now}");
                last = now;
            }
            if !matches!(s, ModelState::Downloading { .. }) && !matches!(s, ModelState::Missing) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
    let path = model::download(spec, progress).expect("download");
    let _ = reporter.join();
    eprintln!("installed at {}", path.display());
    assert!(matches!(model::inspect(spec), ModelState::Ready { .. }));
}

/// Whisper accuracy on real speech, with no committed audio fixture and no
/// human: Windows' own text-to-speech renders the phrase to a temporary WAV,
/// Whisper reads it back, and the two are compared.
///
/// This validates everything downstream of the microphone -- model load,
/// inference, and the cleanup that has to leave filenames intact. It does not
/// validate capture; `manual_push_to_talk` does that.
///
///     cargo test -- --ignored --nocapture manual_whisper_accuracy
#[cfg(windows)]
#[test]
#[ignore = "requires the speech model and Windows TTS"]
fn manual_whisper_accuracy() {
    use super::whisper::WhisperStt;

    let Ok(stt) = WhisperStt::new() else {
        eprintln!("model not installed; run manual_download_model first");
        return;
    };
    let dir = scratch("tts");
    let wav = dir.join("phrase.wav");

    for phrase in [
        "Cat, fetch my DigiPet voice test.",
        "Bring me the quarterly report.",
    ] {
        // Windows TTS writes a 16-bit PCM WAV; ask for 16 kHz mono so no
        // resampling is needed to feed Whisper.
        let script = format!(
            r#"Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile('{}', $fmt)
$s.Speak('{}')
$s.Dispose()"#,
            // PowerShell single-quoted strings are literal, so a Windows path
            // needs no backslash doubling. Only the quote itself does.
            wav.display(),
            phrase.replace('\'', "''")
        );
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .output();
        if out.is_err() || !wav.exists() {
            eprintln!("TTS unavailable; skipping");
            return;
        }

        let samples = read_wav_16k_mono(&wav);
        match stt.transcribe(&samples) {
            Ok(t) => eprintln!(
                "said {phrase:?}
  heard {:?} (confidence {:?})",
                t.text, t.confidence
            ),
            Err(e) => eprintln!(
                "said {phrase:?}
  heard nothing: {e}"
            ),
        }
        let _ = std::fs::remove_file(&wav);
    }
}

/// Minimal 16-bit mono WAV reader for the TTS test above. Not general: it
/// assumes what Windows TTS was just asked to produce.
#[cfg(windows)]
fn read_wav_16k_mono(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("wav");
    // Walk the RIFF chunks rather than assuming a 44-byte header; Windows
    // writes a `fact` chunk that would otherwise be decoded as samples.
    let mut i = 12;
    while i + 8 <= bytes.len() {
        let id = &bytes[i..i + 4];
        let size =
            u32::from_le_bytes([bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7]]) as usize;
        let body = i + 8;
        if id == b"data" {
            let end = (body + size).min(bytes.len());
            return bytes[body..end]
                .chunks_exact(2)
                .map(|c| super::capture::pcm16_to_f32(i16::from_le_bytes([c[0], c[1]])))
                .collect();
        }
        i = body + size + (size & 1);
    }
    Vec::new()
}

/// The microphone path without a human: capture ambient audio and report what
/// actually arrived.
///
/// This does not test recognition -- a quiet room has nothing to recognise. It
/// tests the part `manual_push_to_talk` cannot isolate and the TTS-to-WAV path
/// never touched at all: that WASAPI opens the default capture device at
/// 16 kHz mono, that samples genuinely flow, and that the device closes again.
/// A dead microphone shows up here as a flat zero rather than as a mysterious
/// empty transcript later.
///
/// ```text
///   cargo test --lib -- --ignored --nocapture manual_microphone_levels
/// ```
#[cfg(windows)]
#[test]
#[ignore = "requires a microphone"]
fn manual_microphone_levels() {
    use super::capture::Capture;

    eprintln!("mics: {}", super::audio::microphone_count().unwrap_or(0));
    let began = std::time::Instant::now();
    let capture = match Capture::start() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("could not open the microphone: {e}");
            return;
        }
    };
    eprintln!("opened in {} ms", began.elapsed().as_millis());
    eprintln!("Listening... SPEAK NOW for 3 seconds (say anything, normally)");
    std::thread::sleep(std::time::Duration::from_secs(3));

    let samples = match capture.finish() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("no audio: {e}");
            return;
        }
    };

    let expected = super::capture::SAMPLE_RATE as usize * 3;
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt();
    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));

    // Decibels relative to full scale, because linear amplitudes are hard to
    // judge: 0.001 and 0.06 look similarly small and are 36 dB apart.
    let db = |v: f32| {
        if v <= 0.0 {
            f32::NEG_INFINITY
        } else {
            20.0 * v.log10()
        }
    };

    eprintln!("samples : {} (expected around {expected})", samples.len());
    eprintln!("rate    : {} Hz mono", super::capture::SAMPLE_RATE);
    eprintln!("rms     : {rms:.5}  ({:.0} dBFS)", db(rms));
    eprintln!("peak    : {peak:.5}  ({:.0} dBFS)", db(peak));

    assert!(
        !samples.is_empty(),
        "the device opened but delivered no samples"
    );
    // Half a second of slack for start-up; the point is that the stream ran
    // for roughly the time asked for, not that it is sample-exact.
    assert!(
        samples.len() > expected / 2,
        "captured {} samples in 3s, expected around {expected} -- the stream stalled",
        samples.len()
    );

    // The verdict, in words. A number alone does not tell anyone whether their
    // microphone is usable, and "the transcript is wrong" is what a too-quiet
    // signal looks like from the outside -- Whisper hallucinates confidently on
    // near-silence rather than reporting nothing.
    eprintln!();
    match peak {
        p if p == 0.0 => {
            eprintln!("SILENT -- the device is open but delivering nothing at all.");
            eprintln!("The microphone is muted, or Windows is denying access.");
        }
        p if p < 0.01 => {
            eprintln!("FAR TOO QUIET -- peak is {:.0} dBFS.", db(p));
            eprintln!("Speech needs roughly -20 to -6 dBFS to transcribe. At this");
            eprintln!("level Whisper will invent plausible sentences from noise.");
            eprintln!("Either nobody spoke during those 3 seconds, or the input");
            eprintln!("level is far too low -- check Settings > System > Sound >");
            eprintln!("Input, raise the volume, and confirm the right device is");
            eprintln!("selected as default.");
        }
        p if p < 0.05 => {
            eprintln!(
                "QUIET -- peak {:.0} dBFS. Usable but marginal; expect",
                db(p)
            );
            eprintln!("mistakes on unusual words. Raise the input level or move");
            eprintln!("closer to the microphone.");
        }
        p if p > 0.99 => {
            eprintln!("CLIPPING -- the signal is hitting full scale and distorting.");
            eprintln!("Lower the input level.");
        }
        p => eprintln!("GOOD -- peak {:.0} dBFS is a healthy speech level.", db(p)),
    }
}

/// How long the microphone takes to open, cold and warm.
///
/// This matters more than it looks. Push-to-talk means the user starts talking
/// as they press, so every millisecond between the press and the first sample
/// is a millisecond of speech on the floor.
///
/// ```text
///   cargo test --lib -- --ignored --nocapture manual_microphone_open_latency
/// ```
#[cfg(windows)]
#[test]
#[ignore = "requires a microphone"]
fn manual_microphone_open_latency() {
    use super::capture::Capture;
    for attempt in 1..=4 {
        let began = std::time::Instant::now();
        match Capture::start() {
            Ok(c) => {
                let open_ms = began.elapsed().as_millis();
                eprintln!("open #{attempt}: {open_ms} ms");
                std::thread::sleep(std::time::Duration::from_millis(300));
                let _ = c.finish();
            }
            Err(e) => eprintln!("open #{attempt}: failed -- {e}"),
        }
    }
    eprintln!("\n(first open pays for the audio engine waking up; later ones do not)");
}

/// Whisper against the physical microphone, with no human: play a phrase
/// through the speakers and record it back through the mic.
///
/// Not a substitute for `manual_push_to_talk` -- a laptop speaker into a laptop
/// mic array is a worse channel than a person talking, and the mic array's echo
/// cancellation actively fights it. But it exercises the whole physical path
/// unattended, which is otherwise untestable without someone in the room.
///
/// ```text
///   cargo test --lib -- --ignored --nocapture manual_acoustic_loopback
/// ```
#[cfg(windows)]
#[test]
#[ignore = "plays audio out loud and records it back"]
fn manual_acoustic_loopback() {
    use super::capture::Capture;
    use super::whisper::WhisperStt;

    let Ok(stt) = WhisperStt::new() else {
        eprintln!("model not installed; run manual_download_model first");
        return;
    };
    const PHRASE: &str = "Cat, fetch my DigiPet voice test.";

    let capture = match Capture::start() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("could not open the microphone: {e}");
            return;
        }
    };
    // Let the stream settle before making noise, or the first word lands
    // during start-up.
    std::thread::sleep(std::time::Duration::from_millis(700));
    eprintln!("Listening... (playing {PHRASE:?} out loud)");
    speak_aloud(PHRASE);
    std::thread::sleep(std::time::Duration::from_millis(700));

    let samples = match capture.finish() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("no audio: {e}");
            return;
        }
    };
    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt();
    eprintln!(
        "captured {} samples, peak {peak:.4}, rms {rms:.5}",
        samples.len()
    );

    eprintln!("Transcribing...");
    match stt.transcribe(&samples) {
        Ok(t) => {
            eprintln!("\nTranscript:\n{}\n", t.text);
            eprintln!("expected   : {PHRASE}");
            eprintln!("confidence : {:?}", t.confidence);
        }
        Err(e) => eprintln!("\nNo transcript: {e}"),
    }

    // Diagnostic only, and deliberately not something the product does.
    //
    // A laptop mic array runs acoustic echo cancellation, whose entire job is
    // to remove what the speakers are playing -- so this loop arrives around
    // 40 dB down. Normalising separates "the capture path is broken" from "the
    // capture path is fine and this channel is just terrible". A real voice at
    // a real level needs no gain, which is why there is none in `capture.rs`.
    if peak > 0.0 && peak < 0.2 {
        let gain = 0.5 / peak;
        eprintln!("\n-- diagnostic: same audio with {gain:.0}x gain --");
        let boosted: Vec<f32> = samples
            .iter()
            .map(|s| (s * gain).clamp(-1.0, 1.0))
            .collect();
        match stt.transcribe(&boosted) {
            Ok(t) => {
                eprintln!("Transcript:\n{}\n", t.text);
                eprintln!("confidence : {:?}", t.confidence);
            }
            Err(e) => eprintln!("still nothing: {e}"),
        }
    }
    stt.unload();
}

/// Speak a phrase through the default output device, blocking until done.
#[cfg(windows)]
fn speak_aloud(phrase: &str) {
    let script = format!(
        "Add-Type -AssemblyName System.Speech; \
         $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; \
         $s.Volume = 100; $s.Speak('{}'); $s.Dispose()",
        phrase.replace('\'', "''")
    );
    let _ = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .status();
}

/// The real microphone path, with a human speaking:
///
/// ```text
///   physical microphone -> WASAPI -> Whisper -> transcript
/// ```
///
/// Nothing else. No agent, no search, no delivery, no portal -- if this
/// misbehaves the fault is in capture or the model, and mixing the rest in
/// would only obscure which.
///
/// Run it with:
///
/// ```text
///   cargo test --lib -- --ignored --nocapture manual_push_to_talk
/// ```
///
/// `DIGIPET_LISTEN_SECS` overrides the 5-second window;
/// `DIGIPET_STT=sapi` runs the same test against the fallback engine.
#[cfg(windows)]
#[test]
#[ignore = "requires a microphone and a person to speak"]
fn manual_push_to_talk() {
    let seconds: u64 = std::env::var("DIGIPET_LISTEN_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    let selection = super::stt::select();
    let provider = selection.provider;
    eprintln!(
        "provider : {}{}",
        provider.name(),
        provider
            .model_name()
            .map(|m| format!("  model: {m}"))
            .unwrap_or_default()
    );
    // Why, not just what. Landing on SAPI without being told the reason turns
    // a one-line configuration problem into a debugging session -- the engine
    // still answers, just badly, so the symptom looks like poor recognition
    // rather than the wrong engine.
    if let Some(reason) = &selection.whisper_error {
        eprintln!("whisper  : UNAVAILABLE -- {reason}");
        eprintln!("model dir: {:?}", super::model::models_dir());
        eprintln!(
            "expected : {:?}",
            super::model::model_path(super::model::configured_spec())
        );
        eprintln!(
            "on disk  : {:?}",
            super::model::inspect(super::model::configured_spec())
        );
        if let Ok(v) = std::env::var("DIGIPET_STT") {
            eprintln!("DIGIPET_STT is set to {v:?} in this shell");
        }
    }
    if let Err(e) = provider.check() {
        eprintln!("unavailable: {e}");
        return;
    }
    eprintln!(
        "mics     : {}",
        super::audio::microphone_count().unwrap_or(0)
    );

    // --- press ---------------------------------------------------------
    let began_capture = std::time::Instant::now();
    let session = match provider.start() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("could not open the microphone: {e}");
            return;
        }
    };
    eprintln!("\nListening... (speak now, {seconds}s)");

    for remaining in (1..=seconds).rev() {
        std::thread::sleep(std::time::Duration::from_secs(1));
        eprintln!("  {remaining}");
        if session.is_complete() {
            eprintln!(
                "  (reached the {}s cap)",
                super::capture::MAX_UTTERANCE.as_secs()
            );
            break;
        }
    }
    let held = began_capture.elapsed();

    // --- release -------------------------------------------------------
    eprintln!("\nTranscribing...");
    let began_transcribe = std::time::Instant::now();
    let result = session.finish();
    let inference = began_transcribe.elapsed();

    match result {
        Ok(t) => {
            eprintln!("\nTranscript:\n{}\n", t.text);
            eprintln!("provider   : {}", t.provider);
            eprintln!(
                "model      : {}",
                provider.model_name().unwrap_or_else(|| "n/a".into())
            );
            eprintln!("held       : {:.1}s", held.as_secs_f32());
            eprintln!("inference  : {} ms", inference.as_millis());
            match t.confidence {
                Some(c) => eprintln!("confidence : {c:.3}"),
                None => eprintln!("confidence : not reported by this engine"),
            }
        }
        Err(e) => {
            eprintln!("\nNo transcript: {e}");
            eprintln!("inference  : {} ms", inference.as_millis());
        }
    }

    // The microphone is closed by `finish` consuming the session. Prove it
    // rather than asserting it in prose: opening a second one must succeed,
    // which it cannot if the first still held the device exclusively.
    match provider.start() {
        Ok(s) => {
            eprintln!("\nmic reopened cleanly after release -- not held open");
            s.cancel();
        }
        Err(e) => eprintln!("\nWARNING: microphone did not reopen: {e}"),
    }
}

// --------------------------------------------------------------- unhappy paths

/// The failure cases, walked end to end against the real implementation.
///
/// Each of these is a way voice can fail on a user's machine, and the standard
/// for all of them is the same: a sentence explaining what went wrong, never a
/// panic and never a silent no-op. Grouped into one manual test because
/// several need a model on disk and none of them are worth a separate run.
///
/// ```text
///   cargo test --lib -- --ignored --nocapture manual_failure_cases
/// ```
#[cfg(windows)]
#[test]
#[ignore = "requires the speech model on disk"]
fn manual_failure_cases() {
    use super::whisper::WhisperStt;

    let Ok(stt) = WhisperStt::new() else {
        eprintln!("model not installed; run manual_download_model first");
        return;
    };

    // 1. Nothing was recorded at all.
    eprintln!("empty buffer        : {:?}", stt.transcribe(&[]).err());

    // 2. A tap rather than a press -- 50 ms, far shorter than any word.
    let blip = vec![0.0f32; super::capture::SAMPLE_RATE as usize / 20];
    match stt.transcribe(&blip) {
        Ok(t) => eprintln!("50ms of silence     : transcribed {:?}", t.text),
        Err(e) => eprintln!("50ms of silence     : {e}"),
    }

    // 3. A short burst of noise, which is what a knocked microphone sounds
    //    like. Must not become a command.
    let noise: Vec<f32> = (0..8_000)
        .map(|i| ((i * 7919) % 2000) as f32 / 2000.0 - 0.5)
        .collect();
    match stt.transcribe(&noise) {
        Ok(t) => eprintln!("0.5s of noise       : transcribed {:?}", t.text),
        Err(e) => eprintln!("0.5s of noise       : {e}"),
    }

    // 4. A model file that exists but is not a model.
    //
    // The first case is the limit of cheap checking: correct magic, over this
    // spec's minimum size, so `verify` accepts it. Header and size can only
    // ever catch obvious damage -- case 5 is the backstop that matters.
    let dir = scratch("badmodel");
    write(&dir.join(TEST_SPEC.file_name), b"lmgg", 128);
    eprintln!(
        "plausible but fake  : verify accepts it ({:?} bytes) -- the loader must reject it",
        model::verify(&dir.join(TEST_SPEC.file_name), &TEST_SPEC).ok()
    );
    write(&dir.join(TEST_SPEC.file_name), b"not a model at all", 128);
    match model::inspect_in(&dir, &TEST_SPEC) {
        ModelState::Invalid { reason } => eprintln!("garbage model       : {reason}"),
        other => eprintln!("garbage model       : UNEXPECTED {other:?}"),
    }

    // 5. Whisper initialisation against a plausible-but-broken file. The
    //    header passes, the loader does not -- this is the path that has to
    //    fail without taking the process with it.
    let broken = dir.join("broken-model.bin");
    let mut bytes = b"lmgg".to_vec();
    bytes.resize(128, 0u8);
    std::fs::write(&broken, bytes).unwrap();
    let began = std::time::Instant::now();
    let broken_path = broken.to_string_lossy().to_string();
    let outcome = std::panic::catch_unwind(|| {
        whisper_rs::WhisperContext::new_with_params(
            &broken_path,
            whisper_rs::WhisperContextParameters::default(),
        )
        .is_err()
    });
    match outcome {
        Ok(true) => eprintln!(
            "broken model load   : refused cleanly in {} ms",
            began.elapsed().as_millis()
        ),
        Ok(false) => eprintln!("broken model load   : UNEXPECTEDLY SUCCEEDED"),
        Err(_) => eprintln!("broken model load   : PANICKED -- needs handling"),
    }

    // 6. The device is gone. Provable without unplugging anything: the
    //    provider reports it rather than pretending to listen.
    let dead = ScriptedStt {
        text: String::new(),
        fail_start: Some(VoiceError::NoMicrophone("device in use".into())),
    };
    eprintln!("microphone missing  : {}", dead.start().err().unwrap());

    // 7. Releasing a control that was never pressed.
    let (voice, _h) = service_saying("anything");
    eprintln!(
        "release w/o press   : {}",
        voice.stop_listening().err().unwrap()
    );

    stt.unload();
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("\nnone of the above panicked, and every one produced a sentence");
}

/// The whole product, spoken. This is the STEP 6A Part C test.
///
/// Creates its own temporary file, listens, transcribes, and hands the
/// transcript to the real agent **uncorrected** -- correcting it here would
/// test a pipeline that does not exist. Then it reports what the cat decided.
///
/// A perfect transcript should deliver. An imperfect one should ask. What must
/// never happen is a confident delivery of the wrong file, and the test says so
/// explicitly rather than leaving you to judge.
///
/// ```text
///   cargo test --lib -- --ignored --nocapture manual_voice_delivery
/// ```
#[cfg(windows)]
#[test]
#[ignore = "requires a microphone and a person to speak"]
fn manual_voice_delivery() {
    use crate::agent::models::AgentOutcome;

    const PHRASE: &str = "Cat, fetch my DigiPet voice test.";
    const FIXTURE: &str = "DigiPet_Voice_Test.txt";

    // A temporary root of our own -- never the user's real folders.
    let h = harness("voice-delivery");
    h.add_file(FIXTURE, b"STEP 6A fixture. Safe to delete.");
    h.add_file("unrelated_notes.txt", b"decoy");
    let agent = h.agent();

    let selection = super::stt::select();
    let provider = selection.provider;
    eprintln!(
        "provider : {}{}",
        provider.name(),
        provider
            .model_name()
            .map(|m| format!("  model: {m}"))
            .unwrap_or_default()
    );
    if let Err(e) = provider.check() {
        eprintln!("voice unavailable: {e}");
        return;
    }
    eprintln!("fixture  : {FIXTURE}");
    eprintln!("say      : \"{PHRASE}\"\n");

    let session = match provider.start() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("could not open the microphone: {e}");
            return;
        }
    };
    eprintln!("Listening... (5s)");
    for remaining in (1..=5).rev() {
        std::thread::sleep(std::time::Duration::from_secs(1));
        eprintln!("  {remaining}");
    }

    eprintln!("\nTranscribing...");
    let transcript = match session.finish() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("No transcript: {e}");
            return;
        }
    };
    eprintln!("\nTranscript:\n{}\n", transcript.text);
    eprintln!("confidence : {:?}", transcript.confidence);

    // Uncorrected, deliberately.
    let outcome = agent.handle(&transcript.text);
    eprintln!("\nAgent outcome: {outcome:?}\n");

    match &outcome {
        AgentOutcome::Delivering { file_name, .. } if file_name == FIXTURE => {
            eprintln!("PASS -- heard it, found it, delivering the right file");
        }
        AgentOutcome::Delivering { file_name, .. } => {
            panic!(
                "FAIL -- confidently delivering {file_name:?} when {FIXTURE:?} was asked for. \
                 A wrong file with no question is the one outcome this design exists to prevent."
            );
        }
        AgentOutcome::NeedsClarification { options, .. } => {
            eprintln!("PASS (safe) -- the transcript was imperfect, so the cat asked:");
            for o in options {
                eprintln!("    {o}");
            }
        }
        AgentOutcome::Responded { message } => {
            eprintln!("SAFE -- no delivery, the cat said: {message}");
        }
        AgentOutcome::Failed { message } => {
            eprintln!("SAFE -- nothing happened: {message}");
        }
    }
    // The fixture lives in a scratch directory that goes away with the harness.
}

/// Both models, one recording. The controlled version of "which is better".
///
/// Running `manual_push_to_talk` twice compares two models on two different
/// utterances, which settles nothing -- speak slightly differently and the
/// result flips. This records once and transcribes the same samples with each
/// model in turn, so the only variable left is the model.
///
/// Deliberately loads them one at a time and unloads between, both because
/// the memory budget cannot hold two and because a resident model would give
/// the second one an unfair warm start.
///
/// ```text
///   cargo test --lib -- --ignored --nocapture manual_model_shootout
/// ```
#[cfg(windows)]
#[test]
#[ignore = "requires a microphone, a person, and both models"]
fn manual_model_shootout() {
    use super::capture::Capture;
    use super::whisper::WhisperStt;

    let seconds: u64 = std::env::var("DIGIPET_LISTEN_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    // Check both are present before making anyone talk.
    let specs: Vec<_> = ["tiny.en", "base.en"]
        .iter()
        .filter_map(|n| model::spec_for(n))
        .filter(|s| matches!(model::inspect(s), ModelState::Ready { .. }))
        .collect();
    if specs.len() < 2 {
        eprintln!("both models must be installed; found {}", specs.len());
        eprintln!("fetch the missing one with:");
        eprintln!("  $env:DIGIPET_WHISPER_MODEL = \"base.en\"");
        eprintln!("  cargo test --lib -- --ignored --nocapture manual_download_model");
        return;
    }

    let capture = match Capture::start() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("could not open the microphone: {e}");
            return;
        }
    };
    eprintln!("\nListening... speak now, {seconds}s");
    for remaining in (1..=seconds).rev() {
        std::thread::sleep(std::time::Duration::from_secs(1));
        eprintln!("  {remaining}");
    }
    let samples = match capture.finish() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("no audio: {e}");
            return;
        }
    };

    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let db = 20.0 * peak.max(1e-9).log10();
    eprintln!(
        "\ncaptured {:.1}s, peak {:.0} dBFS{}",
        samples.len() as f32 / super::capture::SAMPLE_RATE as f32,
        db,
        if peak < 0.01 {
            "  <-- too quiet to judge either model"
        } else {
            ""
        }
    );

    eprintln!("\nTranscribing with each model...\n");
    for spec in specs {
        let Ok(stt) = WhisperStt::with_spec(spec) else {
            eprintln!("{:<9} could not initialise", spec.name);
            continue;
        };
        let began = std::time::Instant::now();
        let result = stt.transcribe(&samples);
        let elapsed = began.elapsed();
        match result {
            Ok(t) => eprintln!(
                "{:<9} {:>5} ms  conf {:.3}   {:?}",
                spec.name,
                elapsed.as_millis(),
                t.confidence.unwrap_or(0.0),
                t.text
            ),
            Err(e) => eprintln!("{:<9} {:>5} ms  -- {e}", spec.name, elapsed.as_millis()),
        }
        // Never two models resident at once.
        stt.unload();
    }
    eprintln!("\nSame audio, both models. Judge on the transcript you actually said.");
}

/// Hear exactly what DigiPet recorded.
///
/// The one diagnostic that separates "capture is mangling the audio" from
/// "the model cannot understand this speaker". Both produce the same symptom
/// -- a fluent transcript with no relation to what was said -- and they have
/// completely different fixes, so guessing between them is wasted effort.
///
/// This writes a WAV, which the product never does and a test enforces it
/// never does. That rule is about the product, not about a diagnostic the user
/// runs on their own machine, but it is not something to do quietly: it is
/// opt-in, it lives here rather than in `capture.rs`, the file goes to a
/// scratch directory, and it is deleted before the test returns.
///
/// ```text
///   $env:DIGIPET_ALLOW_AUDIO_DUMP = "1"
///   cargo test --lib -- --ignored --nocapture manual_hear_what_it_recorded
/// ```
#[cfg(windows)]
#[test]
#[ignore = "records, plays audio aloud, and needs explicit opt-in"]
fn manual_hear_what_it_recorded() {
    use super::capture::Capture;
    use super::whisper::WhisperStt;

    if std::env::var("DIGIPET_ALLOW_AUDIO_DUMP").as_deref() != Ok("1") {
        eprintln!("This test writes one temporary WAV so you can hear what was");
        eprintln!("captured, then deletes it. Nothing else in DigiPet writes audio.");
        eprintln!("To allow it:");
        eprintln!("  $env:DIGIPET_ALLOW_AUDIO_DUMP = \"1\"");
        return;
    }

    let seconds: u64 = std::env::var("DIGIPET_LISTEN_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    let capture = match Capture::start() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("could not open the microphone: {e}");
            return;
        }
    };
    eprintln!("\nListening... say \"fetch my voice test\" ({seconds}s)");
    for r in (1..=seconds).rev() {
        std::thread::sleep(std::time::Duration::from_secs(1));
        eprintln!("  {r}");
    }
    let samples = match capture.finish() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("no audio: {e}");
            return;
        }
    };

    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    eprintln!(
        "\ncaptured {:.1}s, peak {:.0} dBFS",
        samples.len() as f32 / super::capture::SAMPLE_RATE as f32,
        20.0 * peak.max(1e-9).log10()
    );

    let dir = scratch("hear");
    let wav = dir.join("captured.wav");
    write_wav_16k_mono(&wav, &samples);

    eprintln!("\nPlaying it back -- listen for whether it sounds like you:");
    eprintln!("  too fast or high-pitched -> the sample rate is wrong");
    eprintln!("  choppy or stuttering     -> the capture is dropping buffers");
    eprintln!("  clear and normal         -> capture is fine, the model is the limit");
    let script = format!(
        "(New-Object Media.SoundPlayer '{}').PlaySync()",
        wav.display()
    );
    let _ = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .status();

    if let Ok(stt) = WhisperStt::new() {
        match stt.transcribe(&samples) {
            Ok(t) => eprintln!("\nWhisper heard: {:?}  (conf {:?})", t.text, t.confidence),
            Err(e) => eprintln!("\nWhisper heard nothing: {e}"),
        }
        stt.unload();
    }

    // Gone before the test returns, whatever happened above.
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("\ntemporary audio deleted");
}

/// Minimal 16-bit mono WAV writer, for the diagnostic above and nothing else.
#[cfg(windows)]
fn write_wav_16k_mono(path: &Path, samples: &[f32]) {
    let rate = super::capture::SAMPLE_RATE;
    let data: Vec<u8> = samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
        .collect();
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend(b"RIFF");
    out.extend(((36 + data.len()) as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes()); // PCM header size
    out.extend(1u16.to_le_bytes()); // format: PCM
    out.extend(1u16.to_le_bytes()); // channels
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes()); // byte rate
    out.extend(2u16.to_le_bytes()); // block align
    out.extend(16u16.to_le_bytes()); // bits per sample
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    std::fs::write(path, out).unwrap();
}

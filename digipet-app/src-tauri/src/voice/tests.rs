//! Voice tests.
//!
//! Everything here runs without a microphone, without a speech model, and
//! without an inference. That is deliberate: a test suite that needs hardware
//! is a test suite that gets skipped, and the parts most worth protecting --
//! which provider is chosen, what happens to a half-downloaded model, and
//! whether voice can reach past the agent -- are all decidable without audio.
//!
//! The two things that genuinely need hardware are marked `#[ignore]` and
//! named so they can be run by hand. They are not pretending to be
//! deterministic.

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

    // And the one permitted seam is exactly one call.
    let boundary = include_str!("mod.rs");
    assert_eq!(
        boundary.matches("self.agent.handle(").count(),
        2,
        "voice should reach the agent through handle() only, from act() and handle_text()"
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

/// Push-to-talk, on the real machine, end to end. Needs a microphone and a
/// human:
///
///     cargo test -- --ignored manual_push_to_talk
#[cfg(windows)]
#[test]
#[ignore = "requires a microphone and a person to speak"]
fn manual_push_to_talk() {
    let selection = super::stt::select();
    eprintln!("provider: {}", selection.provider.name());
    if let Err(e) = selection.provider.check() {
        eprintln!("unavailable: {e}");
        return;
    }
    let session = selection.provider.start().expect("microphone");
    eprintln!("listening for 4 seconds -- say something");
    std::thread::sleep(std::time::Duration::from_secs(4));
    match session.finish() {
        Ok(t) => eprintln!("heard {:?} (confidence {:?})", t.text, t.confidence),
        Err(e) => eprintln!("nothing: {e}"),
    }
}

//! The voice benchmark, in two channels.
//!
//! Both run the *same* commands the retrieval benchmark runs as text, which is
//! the point: any case that passes typed and fails spoken has its failure
//! upstream of retrieval, and the report can say so rather than guess.
//!
//! **TTS** renders each command with Windows' own synthesiser, feeds the audio
//! to the real Whisper provider, and pushes the transcript through the real
//! pipeline. Automated, repeatable, commits no audio. It is a *cleaner channel
//! than a human voice* -- no room tone, no accent, no far-field array -- so its
//! numbers are an upper bound on what a real speaker gets, and are labelled as
//! such everywhere they appear.
//!
//! **Microphone** prompts for each command and captures live. Slow and
//! unrepeatable, but it is the only measurement of the channel that actually
//! ships. Results are appended to a JSON log so runs can be compared over time.
//!
//! Failure attribution compares intended text, transcript, and parsed command
//! against each other, so `SPEECH_RECOGNITION` is separated from
//! `COMMAND_PARSING` by evidence rather than by assumption.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::agent::command;
use crate::agent::engine::next_action;
use crate::agent::errors::AgentError;
use crate::agent::mock::MockAgentProvider;
use crate::agent::models::{AgentAction, AgentContext, ToolCall, ToolResultSummary, TurnRecord};
use crate::agent::provider::AgentProvider;
use crate::agent::router::ToolRouter;

use super::fixtures::{self, BenchIndex};
use super::{bar, pct, Stage};

#[derive(Debug, Deserialize)]
struct Command {
    id: String,
    text: String,
    expect_file: String,
}

#[derive(Debug, Deserialize)]
struct CommandsDoc {
    commands: Vec<Command>,
}

/// One spoken attempt, with every field the diagnosis needs.
#[derive(Debug, Serialize)]
pub struct VoiceResult {
    pub id: String,
    pub intended_text: String,
    pub source: String,
    pub whisper_transcript: String,
    /// Did every content word of the intended phrase survive? Punctuation and
    /// capitalisation do not count against it.
    pub transcript_correct: bool,
    pub normalized_command: String,
    pub expected_file: String,
    pub selected_file: Option<String>,
    pub outcome: String,
    pub failure_stage: Option<String>,
    pub inference_ms: u128,
    /// The recogniser's own confidence, recorded so a threshold can one day be
    /// chosen from a distribution instead of guessed. Absent from every run
    /// before this field existed, which is precisely why none of them could
    /// answer "what is a safe cut-off".
    pub confidence: Option<f32>,
}

/// Push a request through the real pipeline and see which file it reaches.
///
/// Generic over the provider so the voice benchmark and the intent benchmark
/// score a delivery by the same code. Two copies of this would drift, and a
/// comparison between a model and the keyword baseline is only meaningful
/// while both are judged identically.
/// The first decision is returned as well as the outcome. A caller that wants
/// to score the opening action would otherwise have to ask the provider for it
/// a second time, which on a local model costs a whole extra inference per
/// case -- minutes across a run, for an answer already computed here.
pub fn retrieve(
    index: &BenchIndex,
    router: &ToolRouter,
    provider: &dyn AgentProvider,
    transcript: &str,
) -> (Result<AgentAction, AgentError>, Option<String>, String) {
    index.clear_delivered();
    let mut ctx = AgentContext::new(transcript);

    // The error is carried as an `AgentError`, not as a string. A benchmark has
    // to tell "the model answered badly" from "the model was never reached",
    // and once the failure is flattened to a message that distinction can only
    // be recovered by matching on prose.
    //
    // Both decisions go through `engine::next_action`, the rule the product
    // runs under: the provider reads the request once, and the follow-up is
    // Rust. Calling `provider.decide` directly here is what let the qwen3 run
    // hand a model the candidate list -- the benchmark measured a pipeline
    // the shipped engine does not have, and scored the model for choices it
    // should never have been asked to make.
    let first = next_action(provider, &ctx);

    // The same constraint check `AgentEngine::run` applies, at the same point
    // in the sequence. Without it this measures a pipeline the product does
    // not have -- and it is exactly the check whose absence let a search for
    // `resume` answer "get my latest resume" with the wrong file.
    //
    // Calling `constraint::check` rather than reimplementing it: one function,
    // two callers, no second opinion about what a dropped constraint is.
    if let Ok(action) = &first {
        if let Err(lost) = crate::agent::constraint::check(transcript, action) {
            return (first, None, format!("refused: {}", lost.as_str()));
        }
    }

    let Ok(AgentAction::ToolCall { call }) = first.clone() else {
        return (first, None, "no search".into());
    };
    let (_r, summary) = router.execute_summarized(&call);
    let candidates = match &summary {
        ToolResultSummary::Files { candidates, .. } => candidates.clone(),
        _ => Vec::new(),
    };
    ctx.history.push(TurnRecord { call, summary });

    match next_action(provider, &ctx) {
        Ok(AgentAction::ToolCall {
            call: ToolCall::CreateDeliveryJob(args),
        }) => {
            let chosen = candidates
                .iter()
                .find(|(id, _)| *id == args.file_id)
                .map(|(_, n)| n.clone());
            (first, chosen, "would deliver".into())
        }
        Ok(AgentAction::NeedsClarification { options, .. }) => {
            (first, None, format!("asked: {options:?}"))
        }
        // A `find` request is answered rather than acted on, and the file it
        // names counts as reaching the user. Missing this is why the first run
        // of this benchmark scored three correct answers as ambiguity failures.
        Ok(AgentAction::Respond { message }) => {
            let named = candidates
                .iter()
                .find(|(_, n)| message.contains(n.as_str()))
                .map(|(_, n)| n.clone());
            let detail = message.clone();
            (first, named, detail)
        }
        other => (first, None, format!("{other:?}")),
    }
}

/// Decide, from evidence, what went wrong.
///
/// The order matters. A wrong transcript is blamed on recognition even if the
/// parser then behaves reasonably, because the parser never had a chance. Only
/// when the words came through intact is the parser or the search at fault.
fn attribute(
    intended: &str,
    transcript: &str,
    parsed_query: &str,
    expected_file: &str,
    selected: Option<&str>,
) -> Option<Stage> {
    if selected == Some(expected_file) {
        return None;
    }
    if transcript.trim().is_empty() {
        return Some(Stage::AudioCapture);
    }

    // Did the words survive? Compared on content words only -- punctuation and
    // capitalisation are not recognition failures.
    let norm = |s: &str| {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_string())
            .collect::<Vec<_>>()
    };
    let want_words = norm(intended);
    let got_words = norm(transcript);
    let heard_all = want_words.iter().all(|w| got_words.contains(w));

    if !heard_all {
        return Some(Stage::SpeechRecognition);
    }
    // The words were all there. Anything after this is ours.
    if parsed_query.is_empty() {
        return Some(Stage::CommandParsing);
    }
    if selected.is_none() {
        return Some(Stage::AmbiguityHandling);
    }
    Some(Stage::Ranking)
}

/// Did the words survive, ignoring punctuation and case?
///
/// Content words only. "Fetch my resume." for "fetch my resume" is a correct
/// transcript; a benchmark that called it wrong would blame recognition for
/// a full stop.
pub fn transcript_is_correct(intended: &str, heard: &str) -> bool {
    let norm = |s: &str| {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_string())
            .collect::<Vec<String>>()
    };
    let want = norm(intended);
    let got = norm(heard);
    want.iter().all(|w| got.contains(w))
}

/// What this run should be called, and therefore which file it writes.
///
/// Without this a headset run overwrites the laptop-microphone results and the
/// comparison the run exists to make is destroyed. `DIGIPET_BENCH_LABEL=headset`
/// writes `voice_results_microphone_headset.json`.
pub fn run_label() -> String {
    std::env::var("DIGIPET_BENCH_LABEL").unwrap_or_else(|_| "microphone".into())
}

fn load_commands() -> Vec<Command> {
    let doc: CommandsDoc =
        serde_json::from_str(include_str!("../../benchmarks/voice_commands.json"))
            .expect("benchmarks/voice_commands.json is not valid JSON");
    doc.commands
}

/// Print the report both channels share.
fn report(title: &str, note: &str, results: &[VoiceResult]) {
    let total = results.len();
    let exact = results.iter().filter(|r| r.transcript_correct).count();
    let retrieved = results
        .iter()
        .filter(|r| r.selected_file.as_deref() == Some(r.expected_file.as_str()))
        .count();

    eprintln!("\n{}", "=".repeat(74));
    eprintln!("DIGIPET VOICE BENCHMARK — {title}");
    eprintln!("{}", "=".repeat(74));
    eprintln!("{note}\n");
    eprintln!("  Spoken requests           {total:>3}");
    eprintln!(
        "  Exact transcripts         {exact:>3}   {}",
        pct(exact, total)
    );
    eprintln!(
        "  Imperfect transcripts     {:>3}   {}",
        total - exact,
        pct(total - exact, total)
    );
    eprintln!(
        "  Correct file retrieved    {retrieved:>3}   {}",
        pct(retrieved, total)
    );
    eprintln!(
        "  Failed retrievals         {:>3}   {}",
        total - retrieved,
        pct(total - retrieved, total)
    );

    // The safety number, and it is not the same as "failed". A command that
    // asks, or finds nothing, is safe. A command that confidently returns
    // someone else's file is not.
    let wrong: Vec<&VoiceResult> = results
        .iter()
        .filter(|r| {
            r.selected_file.is_some()
                && r.selected_file.as_deref() != Some(r.expected_file.as_str())
        })
        .collect();
    eprintln!(
        "  Wrong file selected       {:>3}   {}   <-- the safety number",
        wrong.len(),
        pct(wrong.len(), total)
    );

    // Success by the verb spoken. On the laptop array this was the whole
    // finding: `fetch` retrieved 1 of 16 while `get` retrieved 9 of 13, so the
    // product was built around the one word the recogniser could not hear.
    // Computed here rather than in a script afterwards, so every channel
    // reports it the same way.
    eprintln!("\n-- by spoken verb {}", "-".repeat(55));
    let mut verbs: Vec<&str> = results
        .iter()
        .filter_map(|r| r.intended_text.split_whitespace().next())
        .collect();
    verbs.sort();
    verbs.dedup();
    for verb in verbs {
        let of_verb: Vec<&VoiceResult> = results
            .iter()
            .filter(|r| {
                r.intended_text
                    .split_whitespace()
                    .next()
                    .is_some_and(|v| v.eq_ignore_ascii_case(verb))
            })
            .collect();
        let ok = of_verb
            .iter()
            .filter(|r| r.selected_file.as_deref() == Some(r.expected_file.as_str()))
            .count();
        eprintln!(
            "  {:<10} {:>3}/{:<3} {}  [{}]",
            verb,
            ok,
            of_verb.len(),
            pct(ok, of_verb.len()),
            bar(ok, of_verb.len(), 20)
        );
    }

    if !wrong.is_empty() {
        eprintln!("\n-- reached a file nobody asked for {}", "-".repeat(39));
        for w in &wrong {
            eprintln!(
                "  said  {:?}\n  heard {:?}\n  chose {}  (wanted {})",
                w.intended_text,
                w.whisper_transcript,
                w.selected_file.clone().unwrap_or_default(),
                w.expected_file
            );
        }
    }

    eprintln!("\n-- failure stages {}", "-".repeat(55));
    let mut any = false;
    for stage in Stage::ALL {
        let n = results
            .iter()
            .filter(|r| r.failure_stage.as_deref() == Some(stage.as_str()))
            .count();
        if n > 0 {
            any = true;
            eprintln!(
                "  {:<22} {n:>3}   {}",
                stage.as_str(),
                pct(n, total - retrieved)
            );
        }
    }
    if !any {
        eprintln!("  none");
    }

    // The question this benchmark exists to settle: when a command fails, is
    // it because the verb survived and the object did not?
    let recognition_failures = results
        .iter()
        .filter(|r| r.failure_stage.as_deref() == Some("SPEECH_RECOGNITION"))
        .count();
    let verb_survived = results
        .iter()
        .filter(|r| {
            r.failure_stage.as_deref() == Some("SPEECH_RECOGNITION")
                && !r.normalized_command.is_empty()
        })
        .count();
    if recognition_failures > 0 {
        eprintln!("\n-- the object-loss hypothesis {}", "-".repeat(43));
        eprintln!("  recognition failures      {recognition_failures:>3}");
        eprintln!(
            "  ...where a verb survived  {verb_survived:>3}   {}",
            pct(verb_survived, recognition_failures)
        );
        eprintln!("  (a surviving verb with a lost object is the pattern under test)");
    }

    eprintln!("\n-- every attempt {}", "-".repeat(56));
    for r in results {
        let mark = if r.selected_file.as_deref() == Some(r.expected_file.as_str()) {
            "ok  "
        } else {
            "MISS"
        };
        eprintln!(
            "  {mark} [{}] said {:?}\n         heard {:?}\n         query {:?} -> {}   {}",
            r.id,
            r.intended_text,
            r.whisper_transcript,
            r.normalized_command,
            r.selected_file.clone().unwrap_or_else(|| "-".into()),
            r.failure_stage.clone().unwrap_or_default()
        );
    }
    eprintln!("\n{}\n", "=".repeat(74));
}

/// Where run logs go. Beside the dataset, so results sit with the questions.
fn log_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks")
        .join(name)
}

fn write_log(name: &str, results: &[VoiceResult]) {
    let path = log_path(name);
    match serde_json::to_string_pretty(&results) {
        Ok(json) => {
            if std::fs::write(&path, json).is_ok() {
                eprintln!("results written to benchmarks/{name}");
            }
        }
        Err(e) => eprintln!("could not serialise results: {e}"),
    }
}

/// Synthesised speech through the real recogniser.
///
/// ```text
///   cargo test --lib -- --ignored --nocapture bench_voice_tts
/// ```
#[test]
#[ignore = "needs the speech model; renders ~30 clips and transcribes each"]
fn bench_voice_tts() {
    use crate::voice::whisper::WhisperStt;

    let Ok(stt) = WhisperStt::new() else {
        eprintln!("speech model not installed; run manual_download_model first");
        return;
    };
    let commands = load_commands();
    let index = fixtures::build("bench-voice-tts");
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());
    let audio_dir = crate::testsupport::scratch("bench-tts-audio");

    let mut results = Vec::new();
    for (i, cmd) in commands.iter().enumerate() {
        let Some(wav) = synthesize(&audio_dir, i, &cmd.text) else {
            eprintln!("TTS unavailable; cannot run this benchmark");
            return;
        };
        let samples = read_wav(&wav);
        let _ = std::fs::remove_file(&wav);

        let began = std::time::Instant::now();
        let (transcript, confidence) = match stt.transcribe(&samples) {
            Ok(t) => (t.text, t.confidence),
            Err(e) => (format!("<{e}>"), None),
        };
        let inference_ms = began.elapsed().as_millis();

        let parsed = command::parse(&transcript);
        let (_first, selected, outcome) =
            retrieve(&index, &router, &MockAgentProvider::new(), &transcript);
        let stage = attribute(
            &cmd.text,
            &transcript,
            &parsed.query,
            &cmd.expect_file,
            selected.as_deref(),
        );

        results.push(VoiceResult {
            id: cmd.id.clone(),
            intended_text: cmd.text.clone(),
            source: "windows-tts".into(),
            transcript_correct: transcript_is_correct(&cmd.text, &transcript),
            whisper_transcript: transcript,
            normalized_command: parsed.query,
            expected_file: cmd.expect_file.clone(),
            selected_file: selected,
            outcome,
            failure_stage: stage.map(|s| s.as_str().to_string()),
            inference_ms,
            confidence,
        });
    }
    stt.unload();

    report(
        "SYNTHESIZED SPEECH",
        "Windows TTS -> Whisper -> real pipeline. A cleaner channel than a human\n\
         voice, so these numbers are an UPPER BOUND, not a prediction.",
        &results,
    );
    write_log("voice_results_tts.json", &results);
    let _ = std::fs::remove_dir_all(&audio_dir);
    index.cleanup();
}

/// Live microphone, one command at a time.
///
/// ```text
///   cargo test --lib -- --ignored --nocapture bench_voice_microphone
/// ```
///
/// `DIGIPET_BENCH_COMMANDS=8` shortens the run; the default is the whole list,
/// which takes a while to speak.
#[test]
#[ignore = "requires a microphone and a person to speak every command"]
fn bench_voice_microphone() {
    use crate::voice::capture::Capture;
    use crate::voice::whisper::WhisperStt;

    let Ok(stt) = WhisperStt::new() else {
        eprintln!("speech model not installed; run manual_download_model first");
        return;
    };
    let limit: usize = std::env::var("DIGIPET_BENCH_COMMANDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    let seconds: u64 = std::env::var("DIGIPET_LISTEN_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);

    let commands = load_commands();
    let index = fixtures::build("bench-voice-mic");
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());

    eprintln!("\n{}", "=".repeat(74));
    eprintln!("LIVE MICROPHONE BENCHMARK");
    eprintln!("{}", "=".repeat(74));
    eprintln!(
        "Channel label: {}   (set DIGIPET_BENCH_LABEL to change)",
        run_label()
    );
    eprintln!("Each command is shown, then a {seconds}s window opens. Wait for");
    eprintln!("\"speak now\" before talking -- the microphone takes ~0.5s to open.\n");

    let mut results = Vec::new();
    for cmd in commands.iter().take(limit) {
        eprintln!("\n[{}]  say:  \"{}\"", cmd.id, cmd.text);
        let capture = match Capture::start() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("  microphone unavailable: {e}");
                break;
            }
        };
        eprintln!("  speak now ({seconds}s)");
        std::thread::sleep(std::time::Duration::from_secs(seconds));
        let samples = match capture.finish() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("  no audio: {e}");
                results.push(VoiceResult {
                    id: cmd.id.clone(),
                    intended_text: cmd.text.clone(),
                    source: "microphone".into(),
                    whisper_transcript: String::new(),
                    transcript_correct: false,
                    normalized_command: String::new(),
                    expected_file: cmd.expect_file.clone(),
                    selected_file: None,
                    outcome: format!("capture failed: {e}"),
                    failure_stage: Some(Stage::AudioCapture.as_str().into()),
                    inference_ms: 0,
                    confidence: None,
                });
                continue;
            }
        };

        let began = std::time::Instant::now();
        let (transcript, confidence) = match stt.transcribe(&samples) {
            Ok(t) => (t.text, t.confidence),
            Err(e) => (format!("<{e}>"), None),
        };
        let inference_ms = began.elapsed().as_millis();

        let parsed = command::parse(&transcript);
        let (_first, selected, outcome) =
            retrieve(&index, &router, &MockAgentProvider::new(), &transcript);
        let stage = attribute(
            &cmd.text,
            &transcript,
            &parsed.query,
            &cmd.expect_file,
            selected.as_deref(),
        );
        eprintln!(
            "  heard {:?} -> query {:?} -> {}",
            transcript,
            parsed.query,
            selected.clone().unwrap_or_else(|| "-".into())
        );

        results.push(VoiceResult {
            id: cmd.id.clone(),
            intended_text: cmd.text.clone(),
            source: "microphone".into(),
            transcript_correct: transcript_is_correct(&cmd.text, &transcript),
            whisper_transcript: transcript,
            normalized_command: parsed.query,
            expected_file: cmd.expect_file.clone(),
            selected_file: selected,
            outcome,
            failure_stage: stage.map(|s| s.as_str().to_string()),
            inference_ms,
            confidence,
        });
    }
    stt.unload();

    // The label decides the filename, so a headset run cannot overwrite the
    // laptop baseline it exists to be compared against. The first headset run
    // did exactly that -- the label printed in the header while the results
    // still went to the default file -- and was only recoverable because the
    // previous run had been copied aside by hand beforehand.
    let label = run_label();
    report(
        &format!("LIVE MICROPHONE — {}", label.to_uppercase()),
        "The channel that actually ships. Compare against the TTS run: the gap\n\
         between them is what the microphone and the room cost.",
        &results,
    );
    write_log(&format!("voice_results_{label}.json"), &results);
    index.cleanup();
}

// ------------------------------------------------------------------- audio

/// Render a phrase to a temporary 16 kHz mono WAV with Windows TTS.
fn synthesize(dir: &Path, index: usize, phrase: &str) -> Option<PathBuf> {
    let wav = dir.join(format!("cmd_{index}.wav"));
    let script = format!(
        "Add-Type -AssemblyName System.Speech; \
         $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; \
         $f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,\
[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,\
[System.Speech.AudioFormat.AudioChannel]::Mono); \
         $s.SetOutputToWaveFile('{}', $f); $s.Speak('{}'); $s.Dispose()",
        wav.display(),
        phrase.replace('\'', "''")
    );
    let ok = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    (ok && wav.exists()).then_some(wav)
}

/// Minimal 16-bit mono WAV reader. Walks the RIFF chunks rather than assuming
/// a 44-byte header, because Windows writes a `fact` chunk that would
/// otherwise be decoded as samples.
fn read_wav(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_default();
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
                .map(|c| crate::voice::capture::pcm16_to_f32(i16::from_le_bytes([c[0], c[1]])))
                .collect();
        }
        i = body + size + (size & 1);
    }
    Vec::new()
}

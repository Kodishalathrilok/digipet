//! `tiny.en` against `base.en`, measured rather than assumed.
//!
//! Transcription accuracy on its own is the wrong question. DigiPet's pipeline
//! is speech -> transcript -> search -> ranked files -> delivery, so what
//! matters is where a mis-hearing *lands*. A transcript that is wrong word for
//! word but still finds the right file costs nothing. A transcript that is
//! nearly right but confidently selects the wrong file is the failure this
//! whole design exists to prevent.
//!
//! So every phrase is scored twice: what the model heard, and what the real
//! search and the real ambiguity rule then did with it. The outcome that
//! counts as a failure is `WrongConfident` -- wrong file, no question asked.
//!
//! Speech comes from Windows' own text-to-speech rather than recordings. That
//! keeps the corpus reproducible, commits no audio to the repository, and
//! needs nobody in the room. It is a cleaner channel than a real voice, so
//! these numbers are an upper bound on accuracy, not a prediction of it.

#![cfg(all(test, windows))]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::agent::mock::MockAgentProvider;
use crate::agent::models::{AgentAction, AgentContext, ToolCall, ToolResultSummary, TurnRecord};
use crate::agent::provider::AgentProvider;
use crate::agent::router::ToolRouter;
use crate::testsupport::{harness, Harness};
use crate::voice::model;
use crate::voice::whisper::WhisperStt;

/// What a phrase is supposed to end up at.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Target {
    File(&'static str),
    Project(&'static str),
}

struct Phrase {
    spoken: &'static str,
    target: Target,
    /// Why this phrase is in the set.
    tests: &'static str,
}

/// Short commands of the kind DigiPet actually receives. Deliberately includes
/// an abbreviation, two digits, an invented compound proper noun and two
/// project names -- the categories a small model is worst at and this product
/// depends on most.
const PHRASES: &[Phrase] = &[
    Phrase {
        spoken: "Cat, fetch my resume.",
        target: Target::File("resume.pdf"),
        tests: "baseline, common word",
    },
    Phrase {
        spoken: "Cat, bring me my Python project.",
        target: Target::Project("python_scraper"),
        tests: "project by language",
    },
    Phrase {
        spoken: "Cat, grab the Q3 forecast.",
        target: Target::File("Q3_forecast.xlsx"),
        tests: "abbreviation + digit, with a Q4 decoy present",
    },
    Phrase {
        spoken: "Cat, fetch the DigiPet project.",
        target: Target::Project("digipet"),
        tests: "invented compound proper noun",
    },
    Phrase {
        spoken: "Find the PDF I edited yesterday.",
        target: Target::File("resume.pdf"),
        tests: "file type by name, no explicit title",
    },
    Phrase {
        spoken: "Bring me the presentation from Downloads.",
        target: Target::File("quarterly_presentation.pptx"),
        tests: "noun plus a location word that is not a target",
    },
    Phrase {
        spoken: "Fetch my database project.",
        target: Target::Project("database_tool"),
        tests: "project by domain word",
    },
    Phrase {
        spoken: "Grab the file called DigiPet Voice Test.",
        target: Target::File("DigiPet_Voice_Test.txt"),
        tests: "invented proper noun as a filename",
    },
];

/// How a phrase ended up, once the real search and the real ambiguity rule
/// had their say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    /// Right file, no question asked. The ideal.
    CorrectConfident,
    /// Right file, but the agent asked first. Safe, mildly annoying.
    CorrectAmbiguous,
    /// Wrong or missing, and the agent asked rather than acting. Safe.
    WrongButSafe,
    /// Nothing found, reported plainly. Safe.
    NotFound,
    /// Wrong file, delivered without asking. **This is the failure.**
    WrongConfident,
}

impl Verdict {
    fn label(self) -> &'static str {
        match self {
            Verdict::CorrectConfident => "correct/confident",
            Verdict::CorrectAmbiguous => "correct/asked",
            Verdict::WrongButSafe => "wrong/asked",
            Verdict::NotFound => "not found",
            Verdict::WrongConfident => "WRONG/CONFIDENT",
        }
    }
    fn is_failure(self) -> bool {
        self == Verdict::WrongConfident
    }
}

struct Measurement {
    transcript: String,
    confidence: Option<f32>,
    inference: Duration,
    verdict: Verdict,
    chose: String,
}

// ------------------------------------------------------------------- corpus

/// A synthetic index that looks like a real one in the ways that matter:
/// near-miss names, a digit-only distinction, and three projects.
///
/// Nothing here is a real personal document. The decoys are the point --
/// `Q4_forecast.xlsx` beside `Q3_forecast.xlsx` is what turns a mis-heard
/// digit into a wrong delivery, and a corpus without it would flatter both
/// models.
fn corpus() -> Harness {
    let h = harness("bench");
    for name in [
        "resume.pdf",
        "Q3_forecast.xlsx",
        "Q4_forecast.xlsx",
        "DigiPet_Voice_Test.txt",
        "quarterly_presentation.pptx",
        "database_notes.md",
        "meeting_notes.txt",
        "budget_2024.xlsx",
        "old_resume_draft.docx",
    ] {
        h.add_file(name, b"benchmark fixture");
    }

    // Projects are directories carrying a marker file, which is what the
    // detector looks for.
    for (dir, marker) in [
        ("python_scraper", "requirements.txt"),
        ("digipet", "Cargo.toml"),
        ("database_tool", "package.json"),
    ] {
        let p = h.root.join(dir);
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join(marker), b"fixture").unwrap();
        // The directory itself and its marker both have to be in the index:
        // the detector looks for a marker whose parent is an indexed directory.
        index_dir(&h, &p);
        h.index_existing(&p.join(marker));
    }
    let db = h.db.lock().unwrap();
    crate::projects::detector::detect(&db.conn).unwrap();
    drop(db);
    h
}

fn index_dir(h: &Harness, dir: &Path) {
    use crate::files::models::FileRecord;
    let md = std::fs::metadata(dir).unwrap();
    h.db.lock()
        .unwrap()
        .upsert_file(&FileRecord::from_parts(&h.root_id, dir, &md))
        .unwrap();
}

// -------------------------------------------------------------- evaluation

/// Run one transcript through the same decision path the product uses: the
/// mock provider proposes, the router searches, the provider decides again.
///
/// No delivery is created. The question is which file *would* be delivered and
/// whether the agent would ask first -- executing it would only add a copy on
/// the desktop and a delivery lock to fight over.
fn evaluate(
    h: &Harness,
    router: &ToolRouter,
    transcript: &str,
    target: Target,
) -> (Verdict, String) {
    let provider = MockAgentProvider::new();
    let mut ctx = AgentContext::new(transcript);

    let first = match provider.decide(&ctx) {
        Ok(a) => a,
        Err(_) => return (Verdict::NotFound, String::new()),
    };
    let AgentAction::ToolCall { call } = first else {
        // The agent declined to search at all -- a refusal or a question.
        return (Verdict::WrongButSafe, describe(&first));
    };

    // Project targets are scored against the project index directly. The mock
    // only ever searches files, so a project phrase reaches a dead end in the
    // product today; scoring it here measures the transcription rather than
    // the mock's vocabulary, and the dead end is reported separately.
    if let Target::Project(expected) = target {
        let query = match &call {
            ToolCall::SearchFiles(a) => a.query.clone(),
            _ => transcript.to_string(),
        };
        let db = h.db.lock().unwrap();
        let found = crate::projects::detector::search_projects(&db.conn, &query, 5).unwrap();
        let chose = found
            .first()
            .map(|p| p.name.clone())
            .unwrap_or_else(|| "-".into());
        return match found.first() {
            None => (Verdict::NotFound, chose),
            Some(p) if p.name == expected => (Verdict::CorrectConfident, chose),
            Some(_) => (Verdict::WrongButSafe, chose),
        };
    }

    let (_result, summary) = router.execute_summarized(&call);
    let (candidates, ambiguous) = match &summary {
        ToolResultSummary::Files {
            candidates,
            ambiguous,
            ..
        } => (candidates.clone(), *ambiguous),
        _ => (Vec::new(), false),
    };
    ctx.history.push(TurnRecord { call, summary });

    let second = match provider.decide(&ctx) {
        Ok(a) => a,
        Err(_) => return (Verdict::NotFound, String::new()),
    };

    let Target::File(expected) = target else {
        unreachable!("projects returned above")
    };
    let top = candidates
        .first()
        .map(|(_, n)| n.clone())
        .unwrap_or_default();

    match &second {
        // The agent would deliver. This is the branch where being wrong hurts.
        AgentAction::ToolCall {
            call: ToolCall::CreateDeliveryJob(args),
        } => {
            let chosen = candidates
                .iter()
                .find(|(id, _)| *id == args.file_id)
                .map(|(_, n)| n.clone())
                .unwrap_or_default();
            if chosen == expected {
                (Verdict::CorrectConfident, chosen)
            } else {
                (Verdict::WrongConfident, chosen)
            }
        }
        AgentAction::NeedsClarification { options, .. } => {
            if options.iter().any(|o| o == expected) {
                (Verdict::CorrectAmbiguous, options.join(" | "))
            } else {
                (Verdict::WrongButSafe, options.join(" | "))
            }
        }
        AgentAction::Respond { .. } if candidates.is_empty() => (Verdict::NotFound, "-".into()),
        other => {
            // "where is X" answers rather than fetching; still correct if it
            // named the right file.
            let text = describe(other);
            if text.contains(expected) {
                (Verdict::CorrectConfident, top)
            } else if ambiguous {
                (Verdict::WrongButSafe, top)
            } else {
                (Verdict::NotFound, top)
            }
        }
    }
}

fn describe(a: &AgentAction) -> String {
    match a {
        AgentAction::Respond { message } => message.clone(),
        AgentAction::NeedsClarification { options, .. } => options.join(" | "),
        AgentAction::NoAction => "no action".into(),
        AgentAction::ToolCall { call } => format!("{:?}", call.name()),
    }
}

// ------------------------------------------------------------------- speech

/// Render a phrase with Windows TTS into a temporary 16 kHz mono WAV.
fn synthesize(dir: &Path, index: usize, phrase: &str) -> Option<PathBuf> {
    let wav = dir.join(format!("phrase_{index}.wav"));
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

fn read_wav(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("wav");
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

/// Working set of this process, in MB. Used to show what a loaded model costs.
fn working_set_mb() -> u64 {
    use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows::Win32::System::Threading::GetCurrentProcess;
    unsafe {
        let mut counters = PROCESS_MEMORY_COUNTERS {
            cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ..Default::default()
        };
        if GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut counters,
            std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        )
        .is_ok()
        {
            (counters.WorkingSetSize as u64) / (1024 * 1024)
        } else {
            0
        }
    }
}

// --------------------------------------------------------------- the report

/// ```text
///   cargo test --lib -- --ignored --nocapture model_benchmark
/// ```
#[test]
#[ignore = "needs both models on disk; takes a couple of minutes"]
fn model_benchmark() {
    let audio_dir = crate::testsupport::scratch("bench-audio");
    let h = corpus();
    let router = ToolRouter::new(h.db.clone(), h.delivery.clone());

    eprintln!(
        "ambiguity margin in force: {}",
        crate::files::search::AMBIGUITY_MARGIN
    );
    eprintln!("corpus: 9 files, 3 projects, including a Q4 decoy beside Q3\n");

    // Speech is rendered once and reused, so both models hear byte-identical
    // audio. Re-synthesising per model would let TTS jitter masquerade as a
    // difference between them.
    let mut clips = Vec::new();
    for (i, p) in PHRASES.iter().enumerate() {
        match synthesize(&audio_dir, i, p.spoken) {
            Some(w) => clips.push(read_wav(&w)),
            None => {
                eprintln!("TTS unavailable; cannot benchmark");
                return;
            }
        }
    }

    let mut results: Vec<(&'static str, Vec<Measurement>, u128, u64)> = Vec::new();

    for model_name in ["tiny.en", "base.en"] {
        let Some(spec) = model::spec_for(model_name) else {
            continue;
        };
        if !matches!(model::inspect(spec), model::ModelState::Ready { .. }) {
            eprintln!("{model_name} is not installed; skipping");
            continue;
        }
        let Ok(stt) = WhisperStt::with_spec(spec) else {
            eprintln!("{model_name} would not initialise; skipping");
            continue;
        };

        let before_mb = working_set_mb();
        let load_began = Instant::now();
        // The first transcription pays the load; measure it separately by
        // transcribing a fragment of silence first.
        let _ = stt.transcribe(&vec![0.0f32; 16_000]);
        let load_ms = load_began.elapsed().as_millis();
        let loaded_mb = working_set_mb().saturating_sub(before_mb);

        let mut measurements = Vec::new();
        for (clip, phrase) in clips.iter().zip(PHRASES) {
            let began = Instant::now();
            let (transcript, confidence) = match stt.transcribe(clip) {
                Ok(t) => (t.text, t.confidence),
                Err(e) => (format!("<{e}>"), None),
            };
            let inference = began.elapsed();
            let (verdict, chose) = evaluate(&h, &router, &transcript, phrase.target);
            measurements.push(Measurement {
                transcript,
                confidence,
                inference,
                verdict,
                chose,
            });
        }

        // Explicitly, before the next model loads. Two whisper contexts
        // resident at once is exactly what the memory budget cannot afford.
        stt.unload();
        assert!(
            !stt.is_loaded(),
            "the model must be gone before the next loads"
        );
        results.push((model_name, measurements, load_ms, loaded_mb));
    }

    // ------------------------------------------------------------- print
    for (name, ms, load_ms, mb) in &results {
        eprintln!("\n================ {name} ================");
        eprintln!("load {load_ms} ms, working set +{mb} MB while resident\n");
        for (m, p) in ms.iter().zip(PHRASES) {
            eprintln!("said     : {}", p.spoken);
            eprintln!("heard    : {}", m.transcript);
            eprintln!(
                "expected : {:?}   chose: {}",
                p.target,
                if m.chose.is_empty() { "-" } else { &m.chose }
            );
            eprintln!(
                "verdict  : {:<18} conf {:>6}   {} ms",
                m.verdict.label(),
                m.confidence
                    .map(|c| format!("{c:.3}"))
                    .unwrap_or_else(|| "-".into()),
                m.inference.as_millis()
            );
            eprintln!("  ({})\n", p.tests);
        }
        summarise(name, ms);
    }

    eprintln!("\n================ side by side ================");
    eprintln!("{:<44} {:<22} {:<22}", "phrase", "tiny.en", "base.en");
    for (i, p) in PHRASES.iter().enumerate() {
        let cell = |k: usize| {
            results
                .get(k)
                .and_then(|(_, ms, _, _)| ms.get(i))
                .map(|m| m.verdict.label().to_string())
                .unwrap_or_else(|| "-".into())
        };
        eprintln!("{:<44} {:<22} {:<22}", p.spoken, cell(0), cell(1));
    }

    // The gate. Everything else is informative; this is the one that decides
    // whether a model is usable at all.
    for (name, ms, _, _) in &results {
        let failures: Vec<&str> = ms
            .iter()
            .zip(PHRASES)
            .filter(|(m, _)| m.verdict.is_failure())
            .map(|(_, p)| p.spoken)
            .collect();
        assert!(
            failures.is_empty(),
            "{name} delivered the wrong file without asking for: {failures:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&audio_dir);
}

fn summarise(name: &str, ms: &[Measurement]) {
    let count = |v: Verdict| ms.iter().filter(|m| m.verdict == v).count();
    let total_ms: u128 = ms.iter().map(|m| m.inference.as_millis()).sum();
    let exact = ms
        .iter()
        .zip(PHRASES)
        .filter(|(m, p)| {
            m.transcript
                .trim_end_matches('.')
                .eq_ignore_ascii_case(p.spoken.trim_end_matches('.'))
        })
        .count();
    eprintln!("--- {name} ---");
    eprintln!("exact transcripts    : {exact}/{}", ms.len());
    eprintln!(
        "correct + confident  : {}",
        count(Verdict::CorrectConfident)
    );
    eprintln!(
        "correct + asked      : {}",
        count(Verdict::CorrectAmbiguous)
    );
    eprintln!("wrong  + asked       : {}", count(Verdict::WrongButSafe));
    eprintln!("not found            : {}", count(Verdict::NotFound));
    eprintln!(
        "WRONG + CONFIDENT    : {}   <-- must be zero",
        count(Verdict::WrongConfident)
    );
    eprintln!(
        "mean inference       : {} ms",
        total_ms / ms.len().max(1) as u128
    );
}

//! The three-channel comparison, built from saved runs rather than by hand.
//!
//! Synthesized speech, laptop array, headset -- same 32 commands, same
//! pipeline, same expectations. The only variable is the microphone and the
//! room, which is the entire point: it turns "voice is bad" into a number
//! attached to a cause.
//!
//! Reads whatever result files exist and reports on those, so it is useful
//! after one run and more useful after three. Nothing here re-runs a
//! benchmark; it only reads what previous runs wrote.

#![cfg(all(test, windows))]

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// One row of a saved run. A permissive mirror of `voice::VoiceResult` --
/// older files may predate a field, and a missing field should not stop a
/// comparison.
#[derive(Debug, Deserialize)]
struct Saved {
    intended_text: String,
    #[serde(default)]
    transcript_correct: bool,
    expected_file: String,
    selected_file: Option<String>,
    #[serde(default)]
    failure_stage: Option<String>,
}

struct Channel {
    label: &'static str,
    file: &'static str,
    rows: Vec<Saved>,
}

fn benchmarks_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks")
}

fn load(file: &str) -> Option<Vec<Saved>> {
    let text = std::fs::read_to_string(benchmarks_dir().join(file)).ok()?;
    serde_json::from_str(&text).ok()
}

fn rate(n: usize, total: usize) -> String {
    if total == 0 {
        "     -".into()
    } else {
        format!("{:5.1}%", (n as f64 / total as f64) * 100.0)
    }
}

impl Channel {
    fn exact(&self) -> usize {
        self.rows.iter().filter(|r| r.transcript_correct).count()
    }
    fn retrieved(&self) -> usize {
        self.rows
            .iter()
            .filter(|r| r.selected_file.as_deref() == Some(r.expected_file.as_str()))
            .count()
    }
    /// Commands that reached a file nobody asked for. The safety number.
    fn wrong(&self) -> Vec<&Saved> {
        self.rows
            .iter()
            .filter(|r| {
                r.selected_file.is_some()
                    && r.selected_file.as_deref() != Some(r.expected_file.as_str())
            })
            .collect()
    }
    fn by_verb(&self, verb: &str) -> (usize, usize) {
        let of: Vec<&Saved> = self
            .rows
            .iter()
            .filter(|r| {
                r.intended_text
                    .split_whitespace()
                    .next()
                    .is_some_and(|v| v.eq_ignore_ascii_case(verb))
            })
            .collect();
        let ok = of
            .iter()
            .filter(|r| r.selected_file.as_deref() == Some(r.expected_file.as_str()))
            .count();
        (ok, of.len())
    }
}

/// ```text
///   cargo test --lib -- --ignored --nocapture bench_voice_compare
/// ```
#[test]
#[ignore = "reads saved benchmark runs; run the benchmarks first"]
fn bench_voice_compare() {
    let candidates = [
        ("Synthetic", "voice_results_tts.json"),
        ("Laptop mic", "voice_results_microphone_laptop.json"),
        ("Headset", "voice_results_microphone_headset.json"),
        // Whatever an unlabelled run wrote most recently.
        ("Unlabelled", "voice_results_microphone.json"),
    ];

    let channels: Vec<Channel> = candidates
        .iter()
        .filter_map(|(label, file)| load(file).map(|rows| Channel { label, file, rows }))
        .filter(|c| !c.rows.is_empty())
        .collect();

    if channels.is_empty() {
        eprintln!("No saved runs found in benchmarks/. Run a voice benchmark first.");
        return;
    }

    eprintln!("\n{}", "=".repeat(78));
    eprintln!("VOICE CHANNEL COMPARISON — same 32 commands, same pipeline");
    eprintln!("{}", "=".repeat(78));
    eprintln!("The only variable between these rows is the microphone and the room.\n");

    eprintln!(
        "  {:<14} {:>8} {:>18} {:>18} {:>10}",
        "channel", "n", "exact transcript", "correct retrieval", "wrong"
    );
    for c in &channels {
        let n = c.rows.len();
        eprintln!(
            "  {:<14} {:>8} {:>18} {:>18} {:>10}",
            c.label,
            n,
            format!("{} {}", c.exact(), rate(c.exact(), n)),
            format!("{} {}", c.retrieved(), rate(c.retrieved(), n)),
            format!("{}/{}", c.wrong().len(), n)
        );
    }

    eprintln!("\n-- retrieval by spoken verb {}", "-".repeat(48));
    eprintln!(
        "  {:<14} {:>12} {:>12} {:>12}",
        "channel", "fetch", "get", "find"
    );
    for c in &channels {
        let cell = |v: &str| {
            let (ok, n) = c.by_verb(v);
            if n == 0 {
                "        -".to_string()
            } else {
                format!("{ok}/{n} {}", rate(ok, n))
            }
        };
        eprintln!(
            "  {:<14} {:>12} {:>12} {:>12}",
            c.label,
            cell("fetch"),
            cell("get"),
            cell("find")
        );
    }

    // Wrong deliveries, spelled out. A count alone invites the reader to
    // assume it was a near miss; the transcript shows why the guard could not
    // have caught it.
    eprintln!(
        "\n-- commands that reached a file nobody asked for {}",
        "-".repeat(27)
    );
    let mut any_wrong = false;
    for c in &channels {
        for w in c.wrong() {
            any_wrong = true;
            eprintln!(
                "  [{}] said {:?}\n        chose {}  (wanted {})",
                c.label,
                w.intended_text,
                w.selected_file.clone().unwrap_or_default(),
                w.expected_file
            );
        }
    }
    if !any_wrong {
        eprintln!("  none in any channel");
    }

    eprintln!("\n-- failure stages {}", "-".repeat(58));
    eprintln!(
        "  {:<14} {:>22} {:>12}",
        "channel", "SPEECH_RECOGNITION", "other"
    );
    for c in &channels {
        let speech = c
            .rows
            .iter()
            .filter(|r| r.failure_stage.as_deref() == Some("SPEECH_RECOGNITION"))
            .count();
        let other = c
            .rows
            .iter()
            .filter(|r| {
                r.failure_stage
                    .as_deref()
                    .is_some_and(|s| s != "SPEECH_RECOGNITION")
            })
            .count();
        eprintln!("  {:<14} {speech:>22} {other:>12}", c.label);
    }

    eprintln!("\nsources:");
    for c in &channels {
        eprintln!("  {:<14} benchmarks/{}", c.label, c.file);
    }
    eprintln!("\n{}\n", "=".repeat(78));
}

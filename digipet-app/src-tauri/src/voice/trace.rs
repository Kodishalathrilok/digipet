//! One press, every stage of the pipeline reported.
//!
//! Built after several days in which the layers kept being confused for one
//! another: a quiet room looked like a broken model, a subtractive parser
//! looked like a bad transcript, a missing model file looked like poor
//! recognition, and a greeting the speaker actually said looked like a
//! hallucination. Every one of those cost hours because the only visible
//! output was the final transcript.
//!
//! So each stage now reports what it received and what it produced. The next
//! failure should name itself rather than be guessed at.

#![cfg(all(test, windows))]

use std::sync::Arc;

use super::models::{Transcript, VoiceError};
use super::stt::SttProvider;

/// ```text
///   cargo test --lib -- --ignored --nocapture manual_pipeline_trace
/// ```
#[test]
#[ignore = "requires a microphone and a person to speak"]
fn manual_pipeline_trace() {
    use crate::agent::command;
    use crate::agent::models::{
        AgentAction, AgentContext, ToolCall, ToolResultSummary, TurnRecord,
    };
    use crate::agent::provider::AgentProvider;
    use crate::agent::router::ToolRouter;
    use crate::testsupport::harness;

    let seconds: u64 = std::env::var("DIGIPET_LISTEN_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    // A small index of plausible names, so retrieval can be judged too. Never
    // the user's real folders.
    let h = harness("trace");
    for name in [
        "resume.pdf",
        "old_resume_draft.docx",
        "project_report.docx",
        "python_notes.md",
        "Q3_forecast.xlsx",
        "DigiPet_Voice_Test.txt",
    ] {
        h.add_file(name, b"trace fixture");
    }
    let router = ToolRouter::new(h.db.clone(), h.delivery.clone());

    // ---------------------------------------------------------------- A
    let selection = super::stt::select();
    let provider = selection.provider;
    eprintln!("== A. engine ==");
    eprintln!("  provider          {}", provider.name());
    eprintln!(
        "  model             {}",
        provider.model_name().unwrap_or_else(|| "n/a".into())
    );
    if let Some(r) = &selection.whisper_error {
        eprintln!("  whisper error     {r}");
    }
    eprintln!("  decoding          beam search(5), lang=en, no_context, temp 0.0 +0.2 fallback");
    eprintln!("  initial prompt    none -- removed, it contaminated transcripts");
    if let Err(e) = provider.check() {
        eprintln!("  unavailable: {e}");
        return;
    }

    let capture = match super::capture::Capture::start() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("\n== B. capture ==\n  could not open the microphone: {e}");
            return;
        }
    };
    eprintln!("\nListening... say a command ({seconds}s)");
    for r in (1..=seconds).rev() {
        std::thread::sleep(std::time::Duration::from_secs(1));
        eprintln!("  {r}");
    }
    let samples = match capture.finish() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("\n== B. capture ==\n  FAILED: {e}");
            return;
        }
    };

    // ---------------------------------------------------------------- B
    let rate = super::capture::SAMPLE_RATE as f32;
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt();
    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let db = |v: f32| 20.0 * v.max(1e-9).log10();
    eprintln!("\n== B. capture ==");
    eprintln!("  duration          {:.2}s", samples.len() as f32 / rate);
    eprintln!("  samples           {}", samples.len());
    eprintln!(
        "  rate              {} Hz mono",
        super::capture::SAMPLE_RATE
    );
    eprintln!("  rms               {rms:.5}  ({:.0} dBFS)", db(rms));
    eprintln!("  peak              {peak:.5}  ({:.0} dBFS)", db(peak));

    // ---------------------------------------------------------------- C
    // Measured exactly the way the trimmer measures it, so this reports what
    // the trimmer will do rather than an independent guess at it.
    let framed: Vec<f32> = samples
        .chunks(320)
        .map(|f| (f.iter().map(|s| s * s).sum::<f32>() / f.len() as f32).sqrt())
        .collect();
    let mut sorted = framed.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let floor = sorted[sorted.len() / 10];
    let threshold = (floor * 3.0).max(0.004);
    eprintln!("\n== C. segmentation ==");
    eprintln!("  noise floor       {floor:.5}  ({:.0} dBFS)", db(floor));
    eprintln!("  speech threshold  {threshold:.5}");
    match (
        framed.iter().position(|e| *e > threshold),
        framed.iter().rposition(|e| *e > threshold),
    ) {
        (Some(f), Some(l)) => {
            eprintln!("  leading silence   {:.2}s", f as f32 * 320.0 / rate);
            eprintln!(
                "  trailing silence  {:.2}s",
                (framed.len() - l - 1) as f32 * 320.0 / rate
            );
            eprintln!(
                "  speech span       {:.2}s",
                (l - f + 1) as f32 * 320.0 / rate
            );
        }
        _ => eprintln!("  nothing above the floor -- the room was silent"),
    }

    // ---------------------------------------------------------------- D
    eprintln!("\n== D. whisper ==");
    let began = std::time::Instant::now();
    let transcript = match transcribe_buffer(&provider, &samples) {
        Ok(t) => {
            eprintln!("  inference         {} ms", began.elapsed().as_millis());
            eprintln!("  raw transcript    {:?}", t.text);
            eprintln!(
                "  confidence        {:?}   (unreliable -- never gates a decision)",
                t.confidence
            );
            t.text
        }
        Err(e) => {
            eprintln!("  FAILED: {e}");
            return;
        }
    };

    // -------------------------------------------------------------- E/F
    eprintln!("\n== E/F. command layer ==");
    let parsed = command::parse(&transcript);
    eprintln!("  intent            {:?}", parsed.intent);
    eprintln!("  query             {:?}", parsed.query);
    eprintln!("  extension         {:?}", parsed.extension);
    eprintln!("  refused dest      {:?}", parsed.refused_destination);

    // ---------------------------------------------------------------- G
    eprintln!("\n== G. retrieval ==");
    let mock = crate::agent::mock::MockAgentProvider::new();
    let mut ctx = AgentContext::new(&transcript);
    match mock.decide(&ctx).unwrap() {
        AgentAction::ToolCall { call } => {
            let (_r, summary) = router.execute_summarized(&call);
            if let ToolResultSummary::Files {
                candidates,
                ambiguous,
                inconclusive,
            } = &summary
            {
                eprintln!("  ambiguous         {ambiguous}");
                // The two refusal signals are separate, and a trace that showed
                // only one would send the reader hunting for the wrong bug.
                eprintln!("  inconclusive      {inconclusive}   (query coverage below the floor)");
                for (i, (_, name)) in candidates.iter().take(5).enumerate() {
                    eprintln!("  candidate {i}       {name}");
                }
            } else {
                eprintln!("  result            {summary:?}");
            }
            ctx.history.push(TurnRecord { call, summary });
            match mock.decide(&ctx).unwrap() {
                AgentAction::ToolCall {
                    call: ToolCall::CreateDeliveryJob(_),
                } => eprintln!("  decision          DELIVER"),
                AgentAction::NeedsClarification { options, .. } => {
                    eprintln!("  decision          ASK {options:?}")
                }
                other => eprintln!("  decision          {}", describe(&other)),
            }
        }
        other => eprintln!("  no search         {}", describe(&other)),
    }

    eprintln!("\nA engine | B capture | C segmentation | D whisper | E/F command | G retrieval");
    eprintln!("Whichever stage first looks wrong is the one to fix.");
}

/// Transcribe a buffer we already hold.
///
/// Only Whisper can do this. SAPI owns the device and returns text, so it has
/// no way to accept samples -- which is also why the trace is Whisper-only.
fn transcribe_buffer(
    provider: &Arc<dyn SttProvider>,
    samples: &[f32],
) -> Result<Transcript, VoiceError> {
    if provider.name() != "whisper" {
        return Err(VoiceError::NoEngine(
            "the pipeline trace needs the whisper provider".into(),
        ));
    }
    super::whisper::WhisperStt::new()?.transcribe(samples)
}

fn describe(a: &crate::agent::models::AgentAction) -> String {
    use crate::agent::models::AgentAction;
    match a {
        AgentAction::Respond { message } => format!("RESPOND {message:?}"),
        AgentAction::NeedsClarification { options, .. } => format!("ASK {options:?}"),
        AgentAction::NoAction => "NO_ACTION".into(),
        AgentAction::ToolCall { call } => format!("TOOL {:?}", call.name()),
    }
}

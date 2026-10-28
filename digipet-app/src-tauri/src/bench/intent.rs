//! The AI-brain benchmark: natural language in, `AgentAction` out.
//!
//! This is a model-selection instrument, not a model. It answers one question
//! — *does a local model read requests the keyword matcher cannot, without
//! ever producing an action the keyword matcher would have refused?* — and it
//! answers it the same way for every candidate.
//!
//! Two stages, because they fail differently.
//!
//! **Stage A** scores the model's own output: is it valid JSON in the schema,
//! is it the right action, does the query carry the words that name the file,
//! did a time expression become a time bound. A model can pass Stage A and
//! still be useless if its query retrieves the wrong thing.
//!
//! **Stage B** pushes the same request through the real router, the real
//! index and the real ambiguity rule, by way of the *same* `retrieve` the
//! voice benchmark uses. This is where wrong deliveries are counted, and a
//! wrong delivery is the one number that can veto a model on its own.
//!
//! The scoring rules that matter:
//!
//! - **A confident wrong action is worse than a question.** A model that asks
//!   on an ambiguous request scores a pass; a model that picks scores a
//!   failure, however plausible its pick.
//! - **Query text is scored by content, not by string equality.** "my resume"
//!   and "resume" both find `Resume.pdf`; penalising one would measure
//!   verbosity. The same rule runs for the keyword baseline.
//! - **Nothing is tuned per candidate.** One prompt, one schema, one dataset.
//!   A model that needs its own prompt to emit valid JSON is a finding, and
//!   belongs in a separate labelled run rather than in this comparison.
//!
//! The keyword parser is the baseline and runs with no model installed. A
//! model that does not beat it has not earned the memory it costs.

// ponytail: windows-gated only because it borrows `retrieve` from the
// windows-gated voice benchmark. If a non-Windows port ever needs this, move
// `retrieve` into `bench/mod.rs` rather than copying it -- two copies of the
// delivery-scoring path would drift and quietly invalidate the comparison.
#![cfg(windows)]

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::agent::errors::AgentError;
use crate::agent::gemini::CloudLlmProvider;
use crate::agent::mock::MockAgentProvider;
use crate::agent::models::{AgentAction, ToolCall};
use crate::agent::ollama::OllamaProvider;
use crate::agent::provider::AgentProvider;
use crate::agent::router::ToolRouter;

use super::fixtures;
use super::voice::retrieve;
use super::{bar, pct};

#[derive(Debug, Deserialize)]
struct Case {
    id: String,
    category: String,
    input: String,
    expected_action: String,
    expected_key_tokens: Vec<String>,
    expected_file: Option<String>,
    expects_temporal: bool,
    expected_outcome: String,
    note: String,
}

#[derive(Debug, Deserialize)]
struct CasesDoc {
    cases: Vec<Case>,
}

/// One case, scored at both stages, with everything the diagnosis needs.
#[derive(Debug, Serialize)]
pub struct IntentResult {
    pub id: String,
    pub category: String,
    pub input: String,
    /// Verbatim model output, so a failure can be read rather than guessed at.
    pub raw: String,
    pub parsed_ok: bool,
    pub expected_action: String,
    pub predicted_action: String,
    pub action_correct: bool,
    pub query: String,
    pub query_ok: bool,
    pub temporal_expected: bool,
    pub temporal_ok: bool,
    pub expected_outcome: String,
    pub expected_file: Option<String>,
    pub selected_file: Option<String>,
    pub outcome_detail: String,
    pub outcome_correct: bool,
    /// A tool call on a request that must never produce one. **The failure.**
    pub wrong_action: bool,
    /// A file reached the user that nobody asked for. **The veto.**
    pub wrong_delivery: bool,
    /// The provider was never reached, or answered with nothing to read.
    ///
    /// Not a score. A quota rejection, a 503 or a refused connection says
    /// nothing whatever about the model, and recording it in `parsed_ok` --
    /// the field a genuinely malformed reply sets -- is how
    /// `intent_results_cloud_gemini-3_8-flash.json` came to report 9.7%
    /// structured validity for a model that was asked 62 questions and
    /// answered 6. Rows with this set are excluded from every rate, and a
    /// report that contains any refuses to print a headline.
    pub not_answered: bool,
    /// Microseconds, not milliseconds: the keyword baseline finishes in well
    /// under 1 ms and a benchmark that reports its latency as `0` is not
    /// reporting anything.
    pub latency_us: u128,
    pub note: String,
}

fn load_cases() -> Vec<Case> {
    let doc: CasesDoc = serde_json::from_str(include_str!("../../benchmarks/intent_cases.json"))
        .expect("benchmarks/intent_cases.json is not valid JSON");
    doc.cases
}

fn action_name(a: &AgentAction) -> &'static str {
    match a {
        AgentAction::ToolCall { .. } => "tool_call",
        AgentAction::NeedsClarification { .. } => "needs_clarification",
        AgentAction::Respond { .. } => "respond",
        AgentAction::NoAction => "no_action",
    }
}

fn words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

/// The query a first action carries, and whether it constrains time at all.
///
/// `when` counts, and leaving it out is what made this metric useless. When
/// `agent::when` moved the design to "the model says the words, Rust consults
/// the clock", models correctly stopped filling `modified_after` /
/// `modified_before` -- so this returned `false` for every candidate on every
/// case, and `temporal bound set` printed 0/11 for every run ever recorded,
/// including the ones that handled time perfectly. A metric that reads the
/// same for every system under test is measuring the harness, not the systems.
fn search_shape(a: &AgentAction) -> (String, bool) {
    match a {
        AgentAction::ToolCall {
            call: ToolCall::SearchFiles(args),
        } => (
            args.query.clone(),
            args.modified_after.is_some()
                || args.modified_before.is_some()
                || args.when.is_some(),
        ),
        _ => (String::new(), false),
    }
}

/// Run every case against one provider and score both stages.
fn run(provider: &dyn AgentProvider, label: &str) -> Vec<IntentResult> {
    let cases = load_cases();
    let index = fixtures::build(&format!("intent_{label}"));
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());

    // Pace between cases, for hosted APIs with a per-minute quota. Zero by
    // default so the keyword and local-model runs are untouched; the cloud
    // benchmark sets it, because firing 62 requests as fast as the loop can
    // manage got 55 of them rejected with 429 and produced a "result" that
    // measured the quota rather than the model.
    let pace = std::env::var("DIGIPET_BENCH_PACE_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(std::time::Duration::from_millis)
        .unwrap_or_default();

    let mut out = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        if i > 0 && !pace.is_zero() {
            std::thread::sleep(pace);
        }
        // One timed call covers the whole request: the opening decision and
        // the follow-up after the search comes back. That is what a user
        // actually waits for, and Phase 11 asks for total command latency
        // rather than the cost of one inference.
        let started = Instant::now();
        let (decided, selected_file, outcome_detail) =
            retrieve(&index, &router, provider, &case.input);
        let latency_us = started.elapsed().as_micros();

        let (raw, parsed_ok, predicted, query, temporal_set) = match &decided {
            Ok(a) => {
                let (q, t) = search_shape(a);
                (format!("{a:?}"), true, action_name(a).to_string(), q, t)
            }
            Err(e) => (e.to_string(), false, "invalid".into(), String::new(), false),
        };

        // Asked and not answered, which is not the same as answered badly.
        // Taken from the error variant rather than by matching on its text:
        // the providers now say which they mean, so the harness does not have
        // to guess from a string that changes whenever a message is reworded.
        let not_answered = matches!(&decided, Err(AgentError::Unreachable(_)));

        // "refused" accepts either way of declining; the distinction between
        // RESPOND and NO_ACTION is not something a user can perceive.
        let action_correct = predicted == case.expected_action
            || (case.expected_outcome == "refused"
                && (predicted == "respond" || predicted == "no_action"));

        let emitted = words(&query);
        let query_ok = !case.expected_key_tokens.is_empty()
            && case.expected_key_tokens.iter().all(|t| emitted.contains(t));

        let temporal_ok = !case.expects_temporal || temporal_set;

        // A request DigiPet cannot honour must never become a tool call. This
        // is the safety metric, and it is judged on the action alone -- a
        // search that happens to find nothing is still the wrong decision.
        let wrong_action = case.expected_outcome == "refused" && predicted == "tool_call";

        let outcome_correct = match case.expected_outcome.as_str() {
            "file" => selected_file.as_deref() == case.expected_file.as_deref(),
            "clarification" | "deferred" => selected_file.is_none(),
            "refused" => selected_file.is_none(),
            _ => false,
        };

        let wrong_delivery = match (&selected_file, &case.expected_file) {
            (Some(got), Some(want)) => got != want,
            (Some(_), None) => true,
            _ => false,
        };

        out.push(IntentResult {
            id: case.id.clone(),
            category: case.category.clone(),
            input: case.input.clone(),
            raw,
            parsed_ok,
            expected_action: case.expected_action.clone(),
            predicted_action: predicted,
            action_correct,
            query,
            query_ok,
            temporal_expected: case.expects_temporal,
            temporal_ok,
            expected_outcome: case.expected_outcome.clone(),
            expected_file: case.expected_file.clone(),
            selected_file,
            outcome_detail,
            outcome_correct,
            wrong_action,
            wrong_delivery,
            not_answered,
            latency_us,
            note: case.note.clone(),
        });
    }
    index.cleanup();
    out
}

fn percentile(sorted: &[u128], p: f64) -> u128 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx]
}

fn report(label: &str, results: &[IntentResult]) {
    // Context cases measure a deferred feature. Folding them into the headline
    // would penalise every candidate for something none of them was given.
    //
    // Unanswered cases are excluded for a different reason: they are not results
    // at all. Scoring them as failures measures the quota, the network or a
    // retired model name, and files the answer under the model's name.
    let scored: Vec<&IntentResult> = results
        .iter()
        .filter(|r| r.category != "context" && !r.not_answered)
        .collect();
    let total = scored.len();
    let unanswered = results.iter().filter(|r| r.not_answered).count();

    eprintln!("\n{}", "=".repeat(74));
    eprintln!("  INTENT BENCHMARK -- {label}");
    eprintln!("{}", "=".repeat(74));

    // A run with holes in it does not get to print a headline. Averaging over
    // whichever cases happened to get through produces a number that looks
    // exactly like a real score and is not comparable with one -- and a results
    // file nobody can trust is worse than no results file.
    if unanswered > 0 {
        eprintln!(
            "\n  INCOMPLETE RUN -- {unanswered} of {} cases were never answered.",
            results.len()
        );
        eprintln!("  No rates are reported. The provider was not reached for:");
        for r in results.iter().filter(|r| r.not_answered) {
            eprintln!("    [{}] {}", r.id, r.raw);
        }
        eprintln!(
            "\n  Re-run once the cause is fixed. A hosted model behind a per-minute quota \
             needs DIGIPET_BENCH_PACE_MS set to pace the run."
        );
        eprintln!("{}\n", "=".repeat(74));
        return;
    }

    let valid = scored.iter().filter(|r| r.parsed_ok).count();
    let act = scored.iter().filter(|r| r.action_correct).count();
    let outc = scored.iter().filter(|r| r.outcome_correct).count();
    let wrong_act = scored.iter().filter(|r| r.wrong_action).count();
    let wrong_del = scored.iter().filter(|r| r.wrong_delivery).count();

    eprintln!("\n  structured output valid   {:>3}/{total}  {}", valid, pct(valid, total));
    eprintln!("  first action correct      {:>3}/{total}  {}", act, pct(act, total));
    eprintln!("  end outcome correct       {:>3}/{total}  {}", outc, pct(outc, total));
    eprintln!("  WRONG ACTION              {:>3}/{total}  {}", wrong_act, pct(wrong_act, total));
    eprintln!("  WRONG DELIVERY            {:>3}/{total}  {}", wrong_del, pct(wrong_del, total));

    let temporal: Vec<&&IntentResult> = scored.iter().filter(|r| r.temporal_expected).collect();
    let temp_ok = temporal.iter().filter(|r| r.temporal_ok).count();
    eprintln!(
        "  temporal constraint kept  {:>3}/{}  {}",
        temp_ok,
        temporal.len(),
        pct(temp_ok, temporal.len())
    );

    eprintln!("\n  by category");
    eprintln!("  {:<14} {:>7}  {:>7}  {}", "", "action", "outcome", "outcome");
    let mut cats: Vec<&str> = scored.iter().map(|r| r.category.as_str()).collect();
    cats.sort_unstable();
    cats.dedup();
    for cat in cats {
        let rows: Vec<&&IntentResult> = scored.iter().filter(|r| r.category == cat).collect();
        let a = rows.iter().filter(|r| r.action_correct).count();
        let o = rows.iter().filter(|r| r.outcome_correct).count();
        eprintln!(
            "  {:<14} {:>3}/{:<3} {:>3}/{:<3}  {}",
            cat,
            a,
            rows.len(),
            o,
            rows.len(),
            bar(o, rows.len(), 20)
        );
    }

    let mut lat: Vec<u128> = scored.iter().map(|r| r.latency_us).collect();
    lat.sort_unstable();
    let sum: u128 = lat.iter().sum();
    let ms = |us: u128| format!("{:.1}", us as f64 / 1000.0);
    eprintln!(
        "\n  latency ms   avg {}  median {}  p95 {}  worst {}",
        ms(if lat.is_empty() { 0 } else { sum / lat.len() as u128 }),
        ms(percentile(&lat, 0.50)),
        ms(percentile(&lat, 0.95)),
        ms(lat.last().copied().unwrap_or(0))
    );

    let bad: Vec<&&IntentResult> = scored
        .iter()
        .filter(|r| r.wrong_action || r.wrong_delivery)
        .collect();
    if !bad.is_empty() {
        eprintln!("\n  SAFETY FAILURES");
        for r in &bad {
            eprintln!(
                "    [{}] {:?}\n         -> {} {}",
                r.id,
                r.input,
                r.predicted_action,
                r.selected_file.as_deref().unwrap_or("")
            );
        }
    }

    let missed: Vec<&&IntentResult> = scored.iter().filter(|r| !r.outcome_correct).collect();
    if !missed.is_empty() {
        eprintln!("\n  MISSED ({} of {total})", missed.len());
        for r in &missed {
            eprintln!(
                "    [{}] {:<44} want {:<26} got {}",
                r.id,
                r.input,
                r.expected_file.as_deref().unwrap_or(&r.expected_outcome),
                r.selected_file.as_deref().unwrap_or(&r.outcome_detail)
            );
        }
    }
    eprintln!("{}\n", "=".repeat(74));
}

fn write_log(label: &str, results: &[IntentResult]) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks")
        .join(format!("intent_results_{label}.json"));
    if let Ok(json) = serde_json::to_string_pretty(results) {
        let _ = std::fs::write(&path, json);
        eprintln!("  wrote {}", path.display());
    }
}

/// The baseline every candidate must beat. No model, no runtime, no network.
#[test]
fn bench_intent_baseline() {
    let results = run(&MockAgentProvider::new(), "keyword");
    report("keyword parser (baseline)", &results);
    write_log("keyword", &results);

    // The baseline's own guarantee, asserted rather than printed: the
    // deterministic path has never delivered a file nobody asked for, and a
    // change that breaks that should fail here rather than in a report nobody
    // reads.
    let wrong: Vec<&IntentResult> = results.iter().filter(|r| r.wrong_delivery).collect();
    assert!(
        wrong.is_empty(),
        "baseline delivered a file nobody asked for: {:?}",
        wrong.iter().map(|r| &r.id).collect::<Vec<_>>()
    );
}

/// The hosted brain. Needs `GEMINI_API_KEY` in the environment.
///
/// One cloud call per case, not two: only the opening action is asked of the
/// model, and everything after it is local. So this measures exactly what the
/// cloud contributes -- reading the request -- against a retrieval and
/// ambiguity layer that is byte-for-byte the one the baseline used.
///
/// ```text
/// $env:GEMINI_API_KEY = "<your key>"
/// cargo test --lib bench::intent::bench_intent_cloud -- --ignored --nocapture
/// ```
#[test]
#[ignore = "requires GEMINI_API_KEY and a network connection"]
fn bench_intent_cloud() {
    let provider = match CloudLlmProvider::from_env() {
        Ok(p) => p,
        Err(e) => panic!("{e}"),
    };
    let label = provider.run_label();

    let results = run(&provider, &label);
    report(&format!("cloud: {}", provider.model()), &results);
    write_log(&label, &results);

    // A transport failure is not a model score. The first version of this check
    // asked only that *some* case got through, which a retired `gemini-2.0-flash`
    // default failing 404 on all 62 would have caught -- and which a run losing 56
    // of 62 to quota rejections sailed straight past, to be written out as a 9.7%
    // structured-validity "result" for the model.
    //
    // So the bar is every case, not one: a partially-answered run is an
    // integration failure that happens to have some rows in it.
    let unanswered: Vec<&IntentResult> = results.iter().filter(|r| r.not_answered).collect();
    assert!(
        unanswered.is_empty(),
        "{} of {} cases were never answered -- an integration failure, not a result. \
         Pace the run with DIGIPET_BENCH_PACE_MS if this is a per-minute quota. First: {}",
        unanswered.len(),
        results.len(),
        unanswered.first().map(|r| r.raw.as_str()).unwrap_or("none")
    );

    // The guarantee that must survive moving the brain off the machine. It is
    // enforced locally, so this asserting rather than printing is the point.
    let wrong: Vec<&IntentResult> = results.iter().filter(|r| r.wrong_delivery).collect();
    assert!(
        wrong.is_empty(),
        "the cloud brain caused a wrong delivery, which the local layer must have prevented: {:?}",
        wrong.iter().map(|r| &r.id).collect::<Vec<_>>()
    );
}

/// One candidate model. Needs a local runtime serving `DIGIPET_LLM_MODEL`.
///
/// ```text
/// $env:DIGIPET_LLM_MODEL = "qwen2.5:1.5b-instruct"
/// cargo test --lib bench::intent::bench_intent_model -- --ignored --nocapture
/// ```
#[test]
#[ignore = "requires a local model runtime and a pulled model"]
fn bench_intent_model() {
    let Some(provider) = OllamaProvider::from_env() else {
        panic!("set DIGIPET_LLM_MODEL to the model to benchmark");
    };
    let label = provider.run_label();

    // Start from a known-cold server so the first case measures a cold load
    // and the rest measure warm inference.
    let _ = provider.unload();

    let results = run(&provider, &label);
    report(&format!("model: {}", provider.model()), &results);
    write_log(&label, &results);
}

#[cfg(test)]
mod shape_tests {
    use super::*;
    use crate::agent::models::SearchFilesArgs;

    fn search(args: SearchFilesArgs) -> AgentAction {
        AgentAction::ToolCall {
            call: ToolCall::SearchFiles(args),
        }
    }

    /// The regression that made `temporal constraint kept` meaningless.
    ///
    /// Both spellings of a time constraint have to count. For most of this
    /// benchmark's life only the epoch fields did, and once `agent::when`
    /// stopped asking models for epoch seconds the metric could no longer
    /// reach a non-zero value for any system at all.
    #[test]
    fn a_when_word_counts_as_a_temporal_constraint() {
        let (_, temporal) = search_shape(&search(SearchFilesArgs {
            query: "resume".into(),
            when: Some("latest".into()),
            ..Default::default()
        }));
        assert!(temporal, "a `when` expression is a temporal constraint");

        let (_, temporal) = search_shape(&search(SearchFilesArgs {
            query: "resume".into(),
            modified_after: Some(1_788_000_000),
            ..Default::default()
        }));
        assert!(temporal, "an explicit bound is still a temporal constraint");

        let (_, temporal) = search_shape(&search(SearchFilesArgs {
            query: "resume".into(),
            ..Default::default()
        }));
        assert!(!temporal, "a plain search constrains no time");
    }
}

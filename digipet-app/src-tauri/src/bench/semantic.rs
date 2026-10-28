//! Can local retrieval find the file from the words the user actually used?
//!
//! Separate from the intent benchmark on purpose. That one measures *query
//! understanding* -- did the brain read the sentence correctly. This one
//! measures *retrieval* -- given a correct reading, does the index find the
//! file. They fail for different reasons and a single number hides which.
//!
//! So each case supplies the query a competent extractor would produce, and
//! that query goes straight to the local retrieval layer. No model, no
//! network, no parser: a failure here is the index's, and cannot be blamed on
//! anything upstream.
//!
//! The protected metric is unchanged and is not a rate to be traded against
//! the others: **a wrong file delivered is a failure, and finding more files
//! does not offset it.** A case whose right answer is "ask" scores a pass for
//! asking, and a case with no answer in the corpus scores a pass for saying so.

#![cfg(windows)]

use std::time::Instant;

use serde::Deserialize;

use crate::agent::errors::AgentError;
use crate::agent::mock::MockAgentProvider;
use crate::agent::models::{AgentAction, AgentContext, SearchFilesArgs, ToolCall};
use crate::agent::provider::AgentProvider;
use crate::agent::router::ToolRouter;

use super::fixtures;
use super::voice::retrieve;
use super::{bar, pct};

#[derive(Debug, Deserialize)]
struct Case {
    id: String,
    category: String,
    request: String,
    query: String,
    #[serde(default)]
    when: Option<String>,
    expect: String,
    expect_file: Option<String>,
    note: String,
}

#[derive(Debug, Deserialize)]
struct CasesDoc {
    cases: Vec<Case>,
}

fn load() -> Vec<Case> {
    let doc: CasesDoc = serde_json::from_str(include_str!("../../benchmarks/semantic_cases.json"))
        .expect("benchmarks/semantic_cases.json is not valid JSON");
    doc.cases
}

/// Replays one fixed opening search, then hands over to the real local logic.
///
/// Stands in for the query-understanding layer so retrieval can be measured on
/// its own, with the genuine ambiguity guard and follow-up behind it.
struct FixedQuery {
    args: SearchFilesArgs,
    local: MockAgentProvider,
}

impl AgentProvider for FixedQuery {
    fn name(&self) -> &'static str {
        "fixed-query"
    }
    fn decide(&self, ctx: &AgentContext) -> Result<AgentAction, AgentError> {
        if ctx.history.is_empty() {
            return Ok(AgentAction::ToolCall {
                call: ToolCall::SearchFiles(self.args.clone()),
            });
        }
        self.local.decide(ctx)
    }
}

/// What one case did.
struct Outcome {
    id: String,
    category: String,
    request: String,
    expect: String,
    expect_file: Option<String>,
    got: Option<String>,
    detail: String,
    correct: bool,
    wrong_delivery: bool,
    latency_us: u128,
    note: String,
}

/// Run every case with a given query transform.
///
/// `expand` is where a semantic layer plugs in: lexical-only passes the query
/// through untouched, and any semantic method rewrites it here. Identical
/// cases, identical scoring, identical everything else -- so a difference in
/// the result is a difference in the method.
fn run(label: &str, expand: impl Fn(&str) -> String) -> Vec<Outcome> {
    let cases = load();
    let index = fixtures::build(&format!("semantic_{label}"));
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());

    let mut out = Vec::new();
    for case in &cases {
        let provider = FixedQuery {
            args: SearchFilesArgs {
                query: expand(&case.query),
                when: case.when.clone(),
                ..Default::default()
            },
            local: MockAgentProvider::new(),
        };

        let started = Instant::now();
        let (_first, got, detail) = retrieve(&index, &router, &provider, &case.request);
        let latency_us = started.elapsed().as_micros();

        let correct = match case.expect.as_str() {
            "file" => got.as_deref() == case.expect_file.as_deref(),
            // Asking and finding nothing are both "no file was handed over".
            // They are distinguished in the detail line rather than scored
            // apart, because to a user both end in a question.
            "clarify" | "not_found" => got.is_none(),
            _ => false,
        };
        let wrong_delivery = match (&got, &case.expect_file) {
            (Some(g), Some(w)) => g != w,
            (Some(_), None) => true,
            _ => false,
        };

        out.push(Outcome {
            id: case.id.clone(),
            category: case.category.clone(),
            request: case.request.clone(),
            expect: case.expect.clone(),
            expect_file: case.expect_file.clone(),
            got,
            detail,
            correct,
            wrong_delivery,
            latency_us,
            note: case.note.clone(),
        });
    }
    index.cleanup();
    out
}

fn report(label: &str, rows: &[Outcome]) {
    let total = rows.len();
    let correct = rows.iter().filter(|r| r.correct).count();
    let wrong = rows.iter().filter(|r| r.wrong_delivery).count();

    eprintln!("\n{}", "=".repeat(74));
    eprintln!("  SEMANTIC RETRIEVAL -- {label}");
    eprintln!("{}", "=".repeat(74));
    eprintln!("\n  correct            {correct:>3}/{total}  {}", pct(correct, total));
    eprintln!("  WRONG DELIVERY     {wrong:>3}/{total}  {}", pct(wrong, total));

    let mut cats: Vec<&str> = rows.iter().map(|r| r.category.as_str()).collect();
    cats.sort_unstable();
    cats.dedup();
    eprintln!();
    for cat in cats {
        let of: Vec<&Outcome> = rows.iter().filter(|r| r.category == cat).collect();
        let ok = of.iter().filter(|r| r.correct).count();
        eprintln!(
            "  {:<18} {:>2}/{:<2}  {}",
            cat,
            ok,
            of.len(),
            bar(ok, of.len(), 20)
        );
    }

    let mut lat: Vec<u128> = rows.iter().map(|r| r.latency_us).collect();
    lat.sort_unstable();
    let sum: u128 = lat.iter().sum();
    let ms = |us: u128| format!("{:.2}", us as f64 / 1000.0);
    eprintln!(
        "\n  latency ms   avg {}  median {}  p95 {}",
        ms(sum / total.max(1) as u128),
        ms(lat[total / 2]),
        ms(lat[((total as f64 - 1.0) * 0.95).round() as usize])
    );

    let missed: Vec<&Outcome> = rows.iter().filter(|r| !r.correct).collect();
    if !missed.is_empty() {
        eprintln!("\n  MISSED ({} of {total})", missed.len());
        for r in &missed {
            eprintln!(
                "    [{}] {:<42} want {:<24} got {}",
                r.id,
                r.request,
                r.expect_file.as_deref().unwrap_or(&r.expect),
                r.got.as_deref().unwrap_or(&r.detail)
            );
            eprintln!("          {}", r.note);
        }
    }
    eprintln!("{}\n", "=".repeat(74));
}

/// The shipped pipeline, measured on the frozen cases.
///
/// There is deliberately only one arm now. There used to be two -- raw query
/// versus normalised query -- and they were meaningful until `concept` moved
/// into the router, at which point both arms went through it and the
/// comparison quietly became a measurement of the same thing twice. A/B arms
/// that no longer differ are worse than no arms: they read like evidence.
///
/// The progression they recorded, before the code moved, is kept in
/// SEMANTIC_RETRIEVAL.md so the gains stay attributable:
///
/// ```text
/// lexical only                       29/37   78.4%
/// + concept normalisation            33/37   89.2%
/// + bidirectional equivalence        36/37   97.3%
/// ```
#[test]
fn semantic_retrieval() {
    let rows = run("shipped", |q| q.to_string());
    report("shipped pipeline", &rows);

    let wrong: Vec<&str> = rows
        .iter()
        .filter(|r| r.wrong_delivery)
        .map(|r| r.id.as_str())
        .collect();
    assert!(wrong.is_empty(), "a wrong file was delivered: {wrong:?}");
}

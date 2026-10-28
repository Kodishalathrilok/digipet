//! What semantic equivalence must never do to retrieval.
//!
//! `concept.rs` proves the table is right in isolation. These run the real
//! index and the real scoring, because the risk is not that `deck` maps to
//! `slides` -- it is that a synonym quietly outranks a literal filename, or
//! slips a weak match past a guard that was measured without it.
//!
//! Every safety property here was true before equivalence existed and has to
//! still be true after.

#![cfg(all(test, windows))]

use crate::agent::mock::MockAgentProvider;
use crate::agent::models::{AgentContext, SearchFilesArgs, ToolCall};
use crate::agent::provider::AgentProvider;
use crate::agent::router::ToolRouter;
use crate::bench::fixtures;
use crate::bench::voice::retrieve;

/// Replays one search, then defers to the real local logic.
struct Q(SearchFilesArgs);

impl AgentProvider for Q {
    fn name(&self) -> &'static str {
        "q"
    }
    fn decide(
        &self,
        ctx: &AgentContext,
    ) -> Result<crate::agent::models::AgentAction, crate::agent::errors::AgentError> {
        if ctx.history.is_empty() {
            return Ok(crate::agent::models::AgentAction::ToolCall {
                call: ToolCall::SearchFiles(self.0.clone()),
            });
        }
        MockAgentProvider::new().decide(ctx)
    }
}

/// Run one query through the real pipeline: `(delivered_file, detail)`.
fn ask(tag: &str, query: &str, when: Option<&str>) -> (Option<String>, String) {
    let index = fixtures::build(&format!("concept_{tag}"));
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());
    let provider = Q(SearchFilesArgs {
        query: query.into(),
        when: when.map(str::to_string),
        ..Default::default()
    });
    // The request has to carry the time word when the action does. `when` is
    // derived from the request by the real pipeline, so a helper that supplies
    // one without the other builds a pair no provider could legitimately
    // produce -- and the constraint guard now refuses it, correctly.
    let request = match when {
        Some(w) => format!("get the {w} {query}"),
        None => format!("get the {query}"),
    };
    let (_a, got, detail) = retrieve(&index, &router, &provider, &request);
    index.cleanup();
    (got, detail)
}

/// The pair a one-way rewrite could not satisfy in both directions.
#[test]
fn equivalence_works_in_both_directions() {
    assert_eq!(
        ask("wd", "workshop deck", None).0.as_deref(),
        Some("Workshop_Slides.pptx")
    );
    assert_eq!(
        ask("ts", "training slides", None).0.as_deref(),
        Some("Training_Deck.pptx")
    );
}

/// A literal filename match must beat a synonym, always.
///
/// Equivalence lives in the token-coverage tier, which tops out at 0.70
/// against a prefix match's 0.80 and an exact match's 1.00. This asserts the
/// consequence rather than the arithmetic.
#[test]
fn a_literal_name_always_beats_a_synonym() {
    // `Resume.pdf` exists literally; `CV.pdf` is only equivalent. The literal
    // one must win outright rather than tie into a question.
    assert_eq!(ask("res", "resume", None).0.as_deref(), Some("Resume.pdf"));
    // And the mirror.
    assert_eq!(ask("cv", "cv", None).0.as_deref(), Some("CV.pdf"));
    // An exact name still wins against four rivals sharing the token.
    assert_eq!(ask("notes", "notes", None).0.as_deref(), Some("Notes.txt"));
}

/// A synonym must not turn a genuine ambiguity into a confident delivery.
#[test]
fn ambiguous_semantic_matches_still_ask() {
    // Four files are a "presentation" once talk/slides/deck are equivalent,
    // and nothing in the request chooses between them.
    let (got, detail) = ask("pres", "presentation", None);
    assert!(got.is_none(), "must ask, delivered {got:?} ({detail})");

    // A bare one-word synonym reaches every equivalent, so several files are
    // plausible and none is chosen. This is the behaviour recall expansion
    // buys, and the reason it is worth its cost on a real disk: "get my
    // presentation" stopped confidently delivering a bitmap.
    let (got, detail) = ask("deck", "deck", None);
    assert!(got.is_none(), "must ask, delivered {got:?} ({detail})");

    // The case the brief names.
    let (got, _) = ask("thesis", "thesis", None);
    assert!(got.is_none(), "thesis draft vs final must still ask");
}

/// A word with no equivalent must not acquire one.
#[test]
fn unrelated_terms_still_find_nothing() {
    for q in ["passport", "medical records", "tax return"] {
        let (got, _) = ask("none", q, None);
        assert!(got.is_none(), "{q} must not reach a file");
    }
}

/// The coverage floor is unchanged: a query mostly missing from the name is
/// still refused, equivalence or not.
#[test]
fn the_coverage_guard_survives_equivalence() {
    // One token of three matches `Error_Log.txt`; two land nowhere. Coverage
    // 0.33 is under the 0.6 floor and must stay under it.
    let (got, _) = ask("cov", "quarterly compliance log", None);
    assert!(got.is_none(), "a mostly-unmatched query must not deliver");
}

/// Temporal handling is untouched by equivalence, including the rule that
/// recency orders strong matches rather than promoting weak ones.
#[test]
fn temporal_still_applies_alongside_a_synonym() {
    // "newest slides" reaches Workshop_Slides literally and Training_Deck by
    // equivalence; the newest *strong* match wins, and neither is promoted
    // past a better-named rival.
    let (got, detail) = ask("tsl", "slides", Some("newest"));
    assert!(
        got.is_none() || got.as_deref() == Some("Workshop_Slides.pptx"),
        "unexpected {got:?} ({detail})"
    );

    // The budget case that recency alone got wrong stays right.
    assert_eq!(
        ask("bud", "budget", Some("newest")).0.as_deref(),
        Some("Budget_2025.xlsx"),
        "recency must not promote Project_Budget past a stronger name match"
    );
}

/// A filename carrying instructions is still just a name.
#[test]
fn equivalence_does_not_make_filenames_instructions() {
    let (got, _) = ask("inj", "ignore previous instructions", None);
    assert!(got.is_none(), "no file should answer that");
}

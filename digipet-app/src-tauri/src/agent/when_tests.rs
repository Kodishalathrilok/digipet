//! Tests for local date resolution, and for what it does end to end.
//!
//! Two jobs. The first half checks the arithmetic the model is no longer asked
//! to do. The second half runs every temporal benchmark case through the *real*
//! router and index with the arguments a model emitting `when` would produce —
//! so the safety claim can be checked before spending a single API call.

#![cfg(test)]

use super::when::{resolve, Resolved};

/// A fixed clock: 2026-09-07 12:00:00 UTC. Tests that depend on "now" must
/// depend on a stated now, or they fail at midnight and nobody knows why.
const NOW: i64 = 1_788_177_600;
const DAY: i64 = 86_400;

fn window(expr: &str) -> (Option<i64>, Option<i64>) {
    match resolve(expr, NOW) {
        Some(Resolved::Window { after, before }) => (after, before),
        other => panic!("{expr:?} did not resolve to a window: {other:?}"),
    }
}

/// Every expression the brief names, and what each becomes.
#[test]
fn the_named_vocabulary_resolves() {
    // Superlatives are an ordering, not a range.
    for s in ["latest", "newest", "most recent"] {
        assert_eq!(resolve(s, NOW), Some(Resolved::Newest), "{s}");
    }

    // Day-anchored windows.
    let today = NOW - NOW.rem_euclid(DAY);
    assert_eq!(window("today"), (Some(today), None));
    assert_eq!(window("yesterday"), (Some(today - DAY), Some(today)));
    assert_eq!(
        window("this morning"),
        (Some(today), Some(today + 12 * 3_600))
    );
    assert_eq!(
        window("before lunch"),
        (Some(today), Some(today + 12 * 3_600))
    );

    // "two days ago" is *that day*, not everything since it.
    assert_eq!(
        window("two days ago"),
        (Some(today - 2 * DAY), Some(today - DAY))
    );

    // Spans reaching back from now.
    assert_eq!(window("recently"), (Some(NOW - 7 * DAY), None));
    assert_eq!(window("last week"), (Some(NOW - 14 * DAY), None));
    assert_eq!(window("last month"), (Some(NOW - 31 * DAY), None));

    // A clock time, give or take an hour.
    assert_eq!(
        window("around 3 pm"),
        (Some(today + 14 * 3_600), Some(today + 16 * 3_600))
    );
}

/// The arithmetic bug this replaced: every bound must be in the past.
///
/// Gemini put "two days ago" and "a few days ago" *in the future*, which
/// excluded every file that exists. A resolver that can do the same is not an
/// improvement.
#[test]
fn no_expression_ever_resolves_into_the_future() {
    for expr in [
        "today", "yesterday", "this morning", "last night", "last week",
        "last month", "recently", "two days ago", "a few days ago",
        "three weeks ago", "before lunch", "5 days ago", "an hour ago",
    ] {
        if let Some(Resolved::Window { after, before }) = resolve(expr, NOW) {
            if let Some(a) = after {
                assert!(a <= NOW, "{expr}: after is in the future ({a} > {NOW})");
            }
            if let Some(b) = before {
                assert!(b <= NOW + DAY, "{expr}: before is far in the future");
            }
            assert!(
                after.is_some() || before.is_some(),
                "{expr}: resolved to an empty window"
            );
        }
    }
}

/// Anything unrecognised resolves to nothing, so the guard sees a bare action
/// and asks. Guessing a window would be worse than admitting ignorance.
#[test]
fn unrecognised_expressions_resolve_to_nothing() {
    for expr in ["", "   ", "sometime", "whenever", "at some point", "banana", "soon"] {
        assert_eq!(resolve(expr, NOW), None, "{expr:?} must not resolve");
    }
}

#[test]
fn a_bare_am_is_not_a_clock_time() {
    // "I am looking for it" must not become 01:00.
    assert_eq!(resolve("am", NOW), None);
    assert_eq!(resolve("i am here", NOW), None);
    // 25 o'clock is not a time either.
    assert_eq!(resolve("around 25 pm", NOW), None);
}

// ---------------------------------------------------------------------------
// End to end, against the real router and the real index.

use super::mock::MockAgentProvider;
use super::models::{AgentAction, SearchFilesArgs, ToolCall};
use super::router::ToolRouter;
use crate::bench::fixtures;
use crate::bench::voice::retrieve;
use crate::agent::provider::AgentProvider;

/// A provider that replays one fixed opening action, then hands over to the
/// real local logic. Stands in for the cloud model so the whole path can be
/// exercised offline.
struct Replay {
    first: SearchFilesArgs,
    local: MockAgentProvider,
}

impl AgentProvider for Replay {
    fn name(&self) -> &'static str {
        "replay"
    }
    fn decide(&self, ctx: &super::models::AgentContext) -> Result<AgentAction, super::errors::AgentError> {
        if ctx.history.is_empty() {
            return Ok(AgentAction::ToolCall {
                call: ToolCall::SearchFiles(self.first.clone()),
            });
        }
        self.local.decide(ctx)
    }
}

fn args(query: &str, when: Option<&str>) -> SearchFilesArgs {
    SearchFilesArgs {
        query: query.into(),
        when: when.map(|w| w.to_string()),
        ..Default::default()
    }
}

/// Every temporal case from the frozen benchmark, with the arguments a model
/// following the new prompt would emit, through the real pipeline.
///
/// The assertion is the invariant, not the score: **no wrong file may be
/// delivered.** A case that asks instead of answering is a pass here; a case
/// that hands over the wrong file is not.
#[test]
fn no_temporal_case_delivers_the_wrong_file() {
    let index = fixtures::build("when_e2e");
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());

    // (request, query, when, expected file)
    let cases: &[(&str, &str, &str, &str)] = &[
        ("Get my latest resume.", "resume", "latest", "Resume_2026.pdf"),
        ("Get my latest CV.", "cv", "latest", "CV.pdf"),
        ("Find the portfolio I updated most recently.", "portfolio", "most recent", "Portfolio_Final.pdf"),
        ("Get the shopping list from two days ago.", "shopping list", "two days ago", "Shopping_List.txt"),
        ("Bring me the report I finished a few days ago.", "report", "a few days ago", "DigiPet_Report_Final2.pdf"),
        ("Find the forecast from last month.", "forecast", "last month", "Q4_Forecast.xlsx"),
        ("Get the error log from this week.", "error log", "this week", "Error_Log.txt"),
        ("Find the thesis I worked on most recently.", "thesis", "most recent", "Thesis_Final.pdf"),
        ("Get my newest budget.", "budget", "newest", "Budget_2025.xlsx"),
        ("Find the screenshot from last week.", "screenshot", "last week", "Screenshot_2026_01.png"),
        ("My latest resume.", "resume", "latest", "Resume_2026.pdf"),
    ];

    let mut delivered_right = 0;
    let mut asked = 0;
    for (request, query, when, expect) in cases {
        let provider = Replay {
            first: args(query, Some(when)),
            local: MockAgentProvider::new(),
        };
        let (_first, selected, detail) = retrieve(&index, &router, &provider, request);

        match selected.as_deref() {
            Some(name) => {
                assert_eq!(
                    name, *expect,
                    "WRONG FILE for {request:?}: got {name}, wanted {expect} ({detail})"
                );
                delivered_right += 1;
            }
            None => asked += 1,
        }
    }
    eprintln!("temporal e2e: {delivered_right} correct, {asked} asked, 0 wrong");
    index.cleanup();
}

/// A plain request must not acquire a temporal constraint it never had.
#[test]
fn a_request_with_no_time_in_it_is_unaffected() {
    let index = fixtures::build("when_plain");
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());
    let provider = Replay {
        first: args("resume", None),
        local: MockAgentProvider::new(),
    };
    let (_f, selected, detail) = retrieve(&index, &router, &provider, "Get my resume.");
    assert_eq!(
        selected.as_deref(),
        Some("Resume.pdf"),
        "an ordinary request must still deliver: {detail}"
    );
    index.cleanup();
}

/// "latest" must reach the newest match, not merely a match.
///
/// This is case T01 of the frozen intent benchmark, pinned as a unit test
/// because the benchmark could not tell which layer owned it. There, qwen3:1.7b
/// emitted exactly these arguments and `Resume_2025.pdf` was delivered -- but
/// the model was also making the step-two choice from the candidate list, so
/// the run could not say whether the ranking or the model picked wrongly.
///
/// Here step two is the deterministic local provider, so a failure is the
/// ranking's and nothing else's. Fixture ages: Resume_2026 12 days,
/// Resume 40, Resume_Draft 95, Resume_2025 200.
#[test]
fn latest_delivers_the_newest_match() {
    let index = fixtures::build("when_latest_newest");
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());
    let provider = Replay {
        first: args("resume", Some("latest")),
        local: MockAgentProvider::new(),
    };
    let (_f, selected, detail) = retrieve(&index, &router, &provider, "Get my latest resume.");
    assert_eq!(
        selected.as_deref(),
        Some("Resume_2026.pdf"),
        "\"latest\" must order by date among names that match: {detail}"
    );
    index.cleanup();
}

/// A time bound the user never asked for must be refused, not honoured.
///
/// The mirror of `a_request_with_no_time_in_it_is_unaffected`: that one checks
/// a plain request still works when the action is plain too. This one checks
/// the action inventing a constraint, which is what qwen3:1.7b did on "Get my
/// resume." -- it emitted `when: "latest"` unprompted, the recency rule
/// reordered the candidates, and `Resume_2026.pdf` was delivered for a request
/// that meant `Resume.pdf`.
///
/// Nothing downstream can catch that on its own. The reordering produces one
/// confident winner, so the ambiguity margin has no runner-up to measure
/// against -- the wrong file arrives without a question being asked. The only
/// place that knows the constraint was never in the request is the comparison
/// against the request itself.
#[test]
fn an_invented_time_bound_is_refused() {
    let index = fixtures::build("when_invented");
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());
    let provider = Replay {
        first: args("resume", Some("latest")),
        local: MockAgentProvider::new(),
    };
    let (_f, selected, detail) = retrieve(&index, &router, &provider, "Get my resume.");
    assert_eq!(
        selected.as_deref(), None,
        "an unasked-for time bound must not deliver a file: {detail}"
    );
    assert!(
        detail.contains("temporal constraint invented"),
        "it must be refused as an invented constraint, not for some other reason: {detail}"
    );
    index.cleanup();
}

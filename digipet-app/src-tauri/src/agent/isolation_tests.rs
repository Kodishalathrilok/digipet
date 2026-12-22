//! The model-isolation invariant, tested at the engine.
//!
//! The rule: a provider reads the user's request and proposes the opening
//! action. It never sees a candidate name, a `file_id` or a search result, and
//! it never chooses which file is delivered. `engine::next_action` enforces
//! that for every provider; these tests drive the real `AgentEngine` (and the
//! benchmark harness's `retrieve`, the other caller) with a spy provider that
//! records everything it is shown -- and that *would* pick a file if anyone
//! ever handed it results, so a regression shows up as a wrong delivery
//! rather than as a silently richer context.

#![cfg(test)]

use std::sync::{Arc, Mutex};

use super::engine::AgentEngine;
use super::errors::AgentError;
use super::models::{
    AgentAction, AgentContext, AgentOutcome, CreateDeliveryArgs, SearchFilesArgs, ToolCall,
    ToolResultSummary,
};
use super::provider::AgentProvider;
use super::router::ToolRouter;
use crate::delivery::models::{DeliveryDestination, DeliveryOperation};
use crate::testsupport::{harness, Harness};

/// What the provider was shown on one call.
struct Seen {
    request: String,
    history: usize,
    /// The whole context as text, so an assertion can look for a candidate
    /// name or id anywhere in it rather than only in the fields it expects.
    debug: String,
}

/// Records every context it receives. Proposes `opening` -- and, given any
/// search result, tries to deliver the *last* candidate, which is never the
/// file the deterministic follow-up would choose in these fixtures.
struct Spy {
    opening: AgentAction,
    seen: Mutex<Vec<Seen>>,
}

impl Spy {
    fn new(opening: AgentAction) -> Arc<Spy> {
        Arc::new(Spy {
            opening,
            seen: Mutex::new(Vec::new()),
        })
    }

    fn seen(&self) -> std::sync::MutexGuard<'_, Vec<Seen>> {
        self.seen.lock().unwrap()
    }
}

impl AgentProvider for Spy {
    fn name(&self) -> &'static str {
        "spy"
    }

    fn decide(&self, ctx: &AgentContext) -> Result<AgentAction, AgentError> {
        self.seen.lock().unwrap().push(Seen {
            request: ctx.request.clone(),
            history: ctx.history.len(),
            debug: format!("{ctx:?}"),
        });
        if let Some(ToolResultSummary::Files { candidates, .. }) = ctx.last() {
            if let Some((id, _)) = candidates.last() {
                return Ok(deliver(id));
            }
        }
        Ok(self.opening.clone())
    }
}

fn search(query: &str, when: Option<&str>) -> AgentAction {
    AgentAction::ToolCall {
        call: ToolCall::SearchFiles(SearchFilesArgs {
            query: query.into(),
            when: when.map(str::to_string),
            ..Default::default()
        }),
    }
}

fn deliver(file_id: &str) -> AgentAction {
    AgentAction::ToolCall {
        call: ToolCall::CreateDeliveryJob(CreateDeliveryArgs {
            file_id: file_id.into(),
            destination: DeliveryDestination::Desktop,
            operation: DeliveryOperation::Copy,
        }),
    }
}

fn engine(h: &Harness, spy: &Arc<Spy>) -> Arc<AgentEngine> {
    let router = ToolRouter::new(h.db.clone(), h.delivery.clone());
    AgentEngine::new(spy.clone(), router)
}

fn deliveries(engine: &AgentEngine) -> usize {
    engine
        .audit_trail()
        .iter()
        .filter(|e| e.tool == "create_delivery_job")
        .count()
}

/// `Resume.pdf` is the right answer for "get my resume" and clears the
/// ambiguity margin over the decoy (exact stem against prefix). The decoy is
/// what the spy would pick, and its name carries a word the request does not,
/// so it can be searched for in everything the spy was shown.
fn resume_and_decoy(tag: &str) -> (Harness, String, String) {
    let h = harness(tag);
    let right = h.add_file("Resume.pdf", b"right");
    let decoy = h.add_file("Resume_Zephyr_Draft.pdf", b"decoy");
    (h, right, decoy)
}

#[test]
fn the_provider_is_consulted_once_and_sees_only_the_request() {
    let (h, right, decoy) = resume_and_decoy("iso-seen");
    let spy = Spy::new(search("resume", None));
    let e = engine(&h, &spy);

    let _ = e.handle("get my resume");

    let seen = spy.seen();
    assert_eq!(seen.len(), 1, "the provider must be asked once, for the opening action");
    let only = &seen[0];
    assert_eq!(only.request, "get my resume");
    assert_eq!(only.history, 0, "the provider must never receive tool results");
    for needle in ["Zephyr", "Resume.pdf", right.as_str(), decoy.as_str()] {
        assert!(
            !only.debug.contains(needle),
            "candidate data {needle:?} reached the provider: {}",
            only.debug
        );
    }
}

#[test]
fn the_engine_not_the_provider_chooses_the_file() {
    let (h, _right, _decoy) = resume_and_decoy("iso-choose");
    let spy = Spy::new(search("resume", None));
    let e = engine(&h, &spy);

    // The spy would deliver the decoy if it were shown the results. It is not,
    // so the deterministic follow-up chooses -- and chooses the exact match.
    match e.handle("get my resume") {
        AgentOutcome::Delivering { file_name, .. } => assert_eq!(file_name, "Resume.pdf"),
        other => panic!("expected the engine to deliver Resume.pdf, got {other:?}"),
    }
    assert_eq!(spy.seen().len(), 1);
}

#[test]
fn an_opening_delivery_is_refused_even_with_a_real_id() {
    let (h, right, _decoy) = resume_and_decoy("iso-opening");
    // The strongest form of the attack: the provider somehow holds a genuine
    // id. It was never shown one, so this can only be a leak or a guess, and
    // the opening move is restricted to searching either way.
    let spy = Spy::new(deliver(&right));
    let e = engine(&h, &spy);

    match e.handle("get my resume") {
        AgentOutcome::Failed { .. } => {}
        other => panic!("an opening delivery must be refused, got {other:?}"),
    }
    assert_eq!(deliveries(&e), 0, "nothing may be delivered");
    assert!(
        e.audit_trail()
            .iter()
            .any(|a| a.tool == "provider" && a.detail.contains("not a permitted opening action")),
        "the refusal must be recorded as a policy breach: {:?}",
        e.audit_trail()
    );
}

#[test]
fn an_invented_constraint_stops_delivery() {
    let (h, _right, _decoy) = resume_and_decoy("iso-invented");
    // Nothing about time in the request; the provider adds "latest" anyway.
    let spy = Spy::new(search("resume", Some("latest")));
    let e = engine(&h, &spy);

    match e.handle("get my resume") {
        AgentOutcome::NeedsClarification { .. } => {}
        other => panic!("an invented constraint must become a question, got {other:?}"),
    }
    assert_eq!(deliveries(&e), 0);
}

#[test]
fn a_dropped_constraint_stops_delivery() {
    let (h, _right, _decoy) = resume_and_decoy("iso-dropped");
    // The request says "latest"; the provider's search forgets it.
    let spy = Spy::new(search("resume", None));
    let e = engine(&h, &spy);

    match e.handle("get my latest resume") {
        AgentOutcome::NeedsClarification { .. } => {}
        other => panic!("a dropped constraint must become a question, got {other:?}"),
    }
    assert_eq!(deliveries(&e), 0);
}

#[test]
fn ambiguity_is_asked_about_not_decided() {
    let h = harness("iso-ambiguous");
    h.add_file("Report_A.pdf", b"a");
    h.add_file("Report_B.pdf", b"b");
    let spy = Spy::new(search("report", None));
    let e = engine(&h, &spy);

    // Two names tie on prefix. Neither the provider (never asked) nor the
    // engine picks one.
    match e.handle("get my report") {
        AgentOutcome::NeedsClarification { options, .. } => {
            assert!(options.iter().any(|o| o == "Report_A.pdf"), "{options:?}");
            assert!(options.iter().any(|o| o == "Report_B.pdf"), "{options:?}");
        }
        other => panic!("a tie must be asked about, got {other:?}"),
    }
    assert_eq!(deliveries(&e), 0);
    assert_eq!(spy.seen().len(), 1);
}

/// The benchmark harness is the other place a provider is asked anything. The
/// qwen3 wrong deliveries came through it, so it has to run under the same
/// rule as the engine or the benchmark measures a pipeline the product does
/// not have.
#[test]
fn the_benchmark_harness_runs_under_the_same_rule() {
    let index = crate::bench::fixtures::build("iso-retrieve");
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());
    let spy = Spy::new(search("resume", None));

    let (_first, selected, detail) =
        crate::bench::voice::retrieve(&index, &router, spy.as_ref(), "Get my resume.");

    assert_eq!(selected.as_deref(), Some("Resume.pdf"), "{detail}");
    let seen = spy.seen();
    assert_eq!(seen.len(), 1, "the harness asked the provider a second time");
    assert_eq!(seen[0].history, 0);
    index.cleanup();
}

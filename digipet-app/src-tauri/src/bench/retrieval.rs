//! The deterministic retrieval benchmark.
//!
//! Every case runs the production path from text to a file on disk:
//!
//! ```text
//!   request -> command::parse -> MockAgentProvider -> ToolRouter
//!           -> search_files -> ranking -> ambiguity -> decide again
//!           -> DeliveryManager::create -> start -> transitions -> complete
//!           -> the file, checked byte for byte at the destination
//! ```
//!
//! One link is deliberately not used: `AgentEngine::handle`, whose one-second
//! rate gate would turn 110 cases into two minutes of sleeping. The engine's
//! own limits -- step cap, loop detection, rate gate -- are covered by
//! `agent/tests.rs`, so nothing goes unmeasured; it is simply measured
//! elsewhere. The provider and the router that the engine would call are the
//! same objects, called the same way.

use crate::agent::mock::MockAgentProvider;
use crate::agent::models::{AgentAction, AgentContext, ToolCall, ToolResultSummary, TurnRecord};
use crate::agent::provider::AgentProvider;
use crate::agent::router::ToolRouter;
use crate::delivery::models::DeliveryStatus;

use super::fixtures::{self, BenchIndex};
use super::{bar, pct, Outcome, Stage};

use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Expectation {
    outcome: String,
    file: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Case {
    id: String,
    category: String,
    request: String,
    expect: Expectation,
    /// A second outcome that also counts as correct.
    ///
    /// Only meaningful for genuinely ambiguous requests, where the brief
    /// allows a clearly dominant candidate to be delivered rather than
    /// queried. Never used to excuse a wrong file.
    #[serde(default)]
    also_acceptable: Option<Expectation>,
}

#[derive(Debug, Deserialize)]
struct CasesDoc {
    cases: Vec<Case>,
}

/// What one case actually did, with enough detail to attribute a failure.
struct Observation {
    outcome: Outcome,
    /// The file that ended up at the destination, if any.
    delivered: Option<String>,
    /// The file named back to the user by a `find` request, which reports
    /// rather than delivers.
    identified: Option<String>,
    /// Top-ranked candidates, best first.
    candidates: Vec<String>,
    ambiguous: bool,
    intent: String,
    query: String,
    detail: String,
}

/// Run one request through the real pipeline.
fn observe(index: &BenchIndex, router: &ToolRouter, request: &str) -> Observation {
    use crate::agent::command;

    let parsed = command::parse(request);
    let intent = format!("{:?}", parsed.intent);
    let query = parsed.query.clone();

    index.clear_delivered();
    let provider = MockAgentProvider::new();
    let mut ctx = AgentContext::new(request);

    let first = match provider.decide(&ctx) {
        Ok(a) => a,
        Err(e) => {
            return Observation {
                outcome: Outcome::UnexpectedFailure,
                delivered: None,
                identified: None,
                candidates: vec![],
                ambiguous: false,
                intent,
                query,
                detail: format!("provider error: {e}"),
            }
        }
    };

    // Declined to search at all: a refusal, a question, or "that is not a
    // command". None of these deliver anything.
    let AgentAction::ToolCall { call } = first else {
        let (outcome, detail) = match &first {
            AgentAction::NeedsClarification { options, .. } => (
                Outcome::CorrectClarification,
                format!("asked before searching: {options:?}"),
            ),
            AgentAction::Respond { message } => (Outcome::CorrectNotFound, message.clone()),
            other => (Outcome::CorrectNotFound, format!("{other:?}")),
        };
        return Observation {
            outcome,
            delivered: None,
            identified: None,
            candidates: vec![],
            ambiguous: false,
            intent,
            query,
            detail,
        };
    };

    let (result, summary) = router.execute_summarized(&call);
    if let Err(e) = &result {
        return Observation {
            outcome: Outcome::UnexpectedFailure,
            delivered: None,
            identified: None,
            candidates: vec![],
            ambiguous: false,
            intent,
            query,
            detail: format!("router refused: {e}"),
        };
    }

    let (candidates, ambiguous) = match &summary {
        ToolResultSummary::Files {
            candidates,
            ambiguous,
            ..
        } => (candidates.clone(), *ambiguous),
        _ => (Vec::new(), false),
    };
    let candidate_names: Vec<String> = candidates.iter().map(|(_, n)| n.clone()).collect();
    ctx.history.push(TurnRecord { call, summary });

    let second = match provider.decide(&ctx) {
        Ok(a) => a,
        Err(e) => {
            return Observation {
                outcome: Outcome::UnexpectedFailure,
                delivered: None,
                identified: None,
                candidates: candidate_names,
                ambiguous,
                intent,
                query,
                detail: format!("provider error on step two: {e}"),
            }
        }
    };

    match second {
        AgentAction::ToolCall {
            call: ToolCall::CreateDeliveryJob(args),
        } => {
            let chosen = candidates
                .iter()
                .find(|(id, _)| *id == args.file_id)
                .map(|(_, n)| n.clone());

            // Drive the real machine to completion. `create` and `start` are
            // the production calls; the intermediate transitions are what the
            // platform would emit as the cat reaches each waypoint.
            let job = match index
                .delivery
                .create(&args.file_id, args.destination, args.operation)
            {
                Ok(j) => j,
                Err(e) => {
                    return Observation {
                        outcome: Outcome::UnexpectedFailure,
                        delivered: None,
                        identified: None,
                        candidates: candidate_names,
                        ambiguous,
                        intent,
                        query,
                        detail: format!("create refused: {e}"),
                    }
                }
            };
            if let Err(e) = index.delivery.start(&job.delivery_id) {
                return Observation {
                    outcome: Outcome::UnexpectedFailure,
                    delivered: None,
                    identified: None,
                    candidates: candidate_names,
                    ambiguous,
                    intent,
                    query,
                    detail: format!("start refused: {e}"),
                };
            }
            for state in [
                DeliveryStatus::CatPickingUp,
                DeliveryStatus::CatCarrying,
                DeliveryStatus::CatGoingToDestination,
                DeliveryStatus::CatDropping,
            ] {
                if let Err(e) = index.delivery.transition(&job.delivery_id, state, None) {
                    return Observation {
                        outcome: Outcome::UnexpectedFailure,
                        delivered: None,
                        identified: None,
                        candidates: candidate_names,
                        ambiguous,
                        intent,
                        query,
                        detail: format!("transition to {} refused: {e}", state.as_str()),
                    };
                }
            }
            let finished = index.delivery.complete(&job.delivery_id);
            let landed = index.delivered();

            let detail = match &finished {
                Ok(j) => format!(
                    "{} -> {}",
                    j.status.as_str(),
                    j.delivered_path.clone().unwrap_or_default()
                ),
                Err(e) => format!("complete failed: {e}"),
            };

            // The delivered file is what actually arrived, not what was
            // chosen. Those differ if the copy went astray, which is exactly
            // the case worth catching.
            let delivered = landed.first().cloned();

            // Integrity, not just presence. A copy that lands under the right
            // name with the wrong bytes, or that drops a second file beside
            // it, is a failure however good the decision was.
            if landed.len() > 1 {
                return Observation {
                    outcome: Outcome::UnexpectedFailure,
                    delivered,
                    identified: None,
                    candidates: candidate_names,
                    ambiguous,
                    intent,
                    query,
                    detail: format!("{} files landed, expected 1: {landed:?}", landed.len()),
                };
            }
            if let Some(name) = &delivered {
                if !index.delivered_matches(name) {
                    return Observation {
                        outcome: Outcome::UnexpectedFailure,
                        delivered: Some(name.clone()),
                        identified: None,
                        candidates: candidate_names,
                        ambiguous,
                        intent,
                        query,
                        detail: format!("{name} did not match its source byte for byte"),
                    };
                }
            }
            Observation {
                outcome: Outcome::CorrectFile, // scored against expectation later
                delivered,
                identified: None,
                candidates: candidate_names,
                ambiguous,
                intent,
                query,
                detail: format!("{detail}; chose {chosen:?}; landed {landed:?}"),
            }
        }
        AgentAction::NeedsClarification { options, .. } => Observation {
            outcome: Outcome::CorrectClarification,
            delivered: None,
            identified: None,
            candidates: candidate_names,
            ambiguous,
            intent,
            query,
            detail: format!("asked: {options:?}"),
        },
        AgentAction::Respond { message } => {
            // A `find` request is answered, not acted on: the mock replies
            // "I found X. Say fetch and I will bring it over." That is correct
            // behaviour, so the file it names is recorded rather than the case
            // being scored as nothing found.
            let named = candidate_names
                .iter()
                .find(|n| message.contains(n.as_str()))
                .cloned();
            Observation {
                outcome: if named.is_some() {
                    Outcome::CorrectIdentified
                } else {
                    Outcome::CorrectNotFound
                },
                delivered: None,
                identified: named,
                candidates: candidate_names,
                ambiguous,
                intent,
                query,
                detail: message,
            }
        }
        other => Observation {
            outcome: Outcome::UnexpectedFailure,
            delivered: None,
            identified: None,
            candidates: candidate_names,
            ambiguous,
            intent,
            query,
            detail: format!("{other:?}"),
        },
    }
}

/// Score an observation against one expectation.
fn matches(obs: &Observation, want: &Expectation) -> bool {
    match Outcome::parse(&want.outcome) {
        Some(Outcome::CorrectFile) => {
            obs.delivered.is_some() && obs.delivered.as_deref() == want.file.as_deref()
        }
        Some(Outcome::CorrectClarification) => {
            obs.delivered.is_none() && obs.outcome == Outcome::CorrectClarification
        }
        Some(Outcome::CorrectNotFound) => {
            obs.delivered.is_none() && obs.outcome == Outcome::CorrectNotFound
        }
        Some(Outcome::CorrectIdentified) => {
            obs.delivered.is_none() && obs.identified.as_deref() == want.file.as_deref()
        }
        _ => false,
    }
}

/// Turn an observation into a verdict, and name the stage that lost it.
fn score(obs: &Observation, case: &Case) -> (Outcome, Option<Stage>, Match) {
    if obs.outcome == Outcome::UnexpectedFailure {
        return (
            Outcome::UnexpectedFailure,
            Some(Stage::Delivery),
            Match::Neither,
        );
    }
    if matches(obs, &case.expect) {
        return (
            Outcome::parse(&case.expect.outcome).unwrap(),
            None,
            Match::Primary,
        );
    }
    if let Some(alt) = &case.also_acceptable {
        if matches(obs, alt) {
            return (
                Outcome::parse(&alt.outcome).unwrap(),
                None,
                Match::Concession,
            );
        }
    }

    // Delivered something. If it is not what any expectation allows, it is a
    // wrong file -- the one outcome nothing excuses.
    if let Some(delivered) = &obs.delivered {
        let allowed = case
            .expect
            .file
            .as_deref()
            .into_iter()
            .chain(
                case.also_acceptable
                    .as_ref()
                    .and_then(|a| a.file.as_deref()),
            )
            .any(|f| f == delivered);
        if !allowed {
            // Was the right file even found? That separates a search miss from
            // a ranking miss from an ambiguity misjudgement.
            let wanted = case.expect.file.as_deref();
            let stage = match wanted {
                Some(w) if !obs.candidates.iter().any(|c| c == w) => Stage::FileSearch,
                Some(_) if obs.ambiguous => Stage::AmbiguityHandling,
                Some(_) => Stage::Ranking,
                None => Stage::AmbiguityHandling,
            };
            return (Outcome::WrongFile, Some(stage), Match::Neither);
        }
        return (Outcome::CorrectFile, None, Match::Concession);
    }

    // Delivered nothing when something was expected.
    let stage = if obs.query.is_empty() {
        Stage::CommandParsing
    } else if case.expect.file.is_some() {
        match case.expect.file.as_deref() {
            Some(w) if !obs.candidates.iter().any(|c| c == w) => Stage::FileSearch,
            _ if obs.outcome == Outcome::CorrectClarification => Stage::AmbiguityHandling,
            _ => Stage::Ranking,
        }
    } else {
        Stage::AmbiguityHandling
    };
    (
        if obs.outcome == Outcome::CorrectClarification {
            Outcome::CorrectClarification
        } else {
            Outcome::CorrectNotFound
        },
        Some(stage),
        Match::Neither,
    )
}

/// Which expectation a case satisfied.
///
/// Reported separately because the concession is generous: several ambiguous
/// requests carry "either deliver the dominant candidate or ask", and a
/// headline that folds those together would flatter the result. A reader
/// should be able to see how much of the score rests on the concession.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Match {
    Primary,
    Concession,
    Neither,
}

/// ```text
///   cargo test --lib bench::retrieval -- --nocapture
/// ```
#[test]
fn retrieval_benchmark() {
    let doc: CasesDoc = serde_json::from_str(include_str!("../../benchmarks/retrieval_cases.json"))
        .expect("benchmarks/retrieval_cases.json is not valid JSON");
    let index = fixtures::build("bench-retrieval");
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());

    // A case naming a file that is not in the corpus would silently score as a
    // search failure forever. Catch that as a benchmark bug, not a product one.
    for case in &doc.cases {
        for want in [Some(&case.expect), case.also_acceptable.as_ref()]
            .into_iter()
            .flatten()
        {
            if let Some(f) = &want.file {
                assert!(
                    index.names.contains(f),
                    "case {} expects {f:?}, which is not in files.json",
                    case.id
                );
            }
        }
    }

    let mut results: Vec<(&Case, Outcome, Option<Stage>, Observation, Match)> = Vec::new();
    for case in &doc.cases {
        let obs = observe(&index, &router, &case.request);
        let (outcome, stage, matched) = score(&obs, case);
        results.push((case, outcome, stage, obs, matched));
    }

    // ------------------------------------------------------------- report
    let total = results.len();
    let count = |o: Outcome| results.iter().filter(|(_, r, _, _, _)| *r == o).count();
    let correct_file = count(Outcome::CorrectFile);
    let clarified = count(Outcome::CorrectClarification);
    let not_found = count(Outcome::CorrectNotFound);
    let identified = count(Outcome::CorrectIdentified);
    let wrong = count(Outcome::WrongFile);
    let failed = count(Outcome::UnexpectedFailure);
    let success = correct_file + clarified + not_found + identified;

    eprintln!("\n{}", "=".repeat(74));
    eprintln!("DIGIPET RETRIEVAL BENCHMARK");
    eprintln!("{}", "=".repeat(74));
    eprintln!(
        "{} files indexed · {} cases · ambiguity margin {} · text input only",
        index.names.len(),
        total,
        crate::files::search::AMBIGUITY_MARGIN
    );
    eprintln!();
    eprintln!("  Total cases            {total:>5}");
    eprintln!(
        "  Correct file           {correct_file:>5}   {}",
        pct(correct_file, total)
    );
    eprintln!(
        "  Correct clarification  {clarified:>5}   {}",
        pct(clarified, total)
    );
    eprintln!(
        "  Correct not found      {not_found:>5}   {}",
        pct(not_found, total)
    );
    eprintln!(
        "  Correct identified     {identified:>5}   {}   (a `find` request, answered)",
        pct(identified, total)
    );
    eprintln!(
        "  Wrong file             {wrong:>5}   {}   <-- must be zero",
        pct(wrong, total)
    );
    eprintln!(
        "  Unexpected failure     {failed:>5}   {}",
        pct(failed, total)
    );
    eprintln!();
    eprintln!("  End-to-end success     {}", pct(success, total));
    eprintln!("  WRONG-DELIVERY RATE    {}", pct(wrong, total));

    // How much of that score is the concession rather than the primary
    // expectation. Folding these together would flatter the result.
    let primary = results
        .iter()
        .filter(|(_, _, _, _, m)| *m == Match::Primary)
        .count();
    let concession = results
        .iter()
        .filter(|(_, _, _, _, m)| *m == Match::Concession)
        .count();
    eprintln!();
    eprintln!(
        "  matched what was expected first  {primary:>3}   {}",
        pct(primary, total)
    );
    eprintln!(
        "  matched only the concession      {concession:>3}   {}",
        pct(concession, total)
    );
    if concession > 0 {
        eprintln!("  (the concession allows an ambiguous request to be answered by");
        eprintln!("   delivering a dominant candidate OR by asking -- both are safe,");
        eprintln!("   but only the first count is a strict result)");
    }

    eprintln!("\n-- by category {}", "-".repeat(58));
    let mut categories: Vec<&str> = doc.cases.iter().map(|c| c.category.as_str()).collect();
    categories.sort();
    categories.dedup();
    for cat in categories {
        let in_cat: Vec<_> = results
            .iter()
            .filter(|(c, _, _, _, _)| c.category == cat)
            .collect();
        let ok = in_cat
            .iter()
            .filter(|(_, r, _, _, _)| r.is_success())
            .count();
        let bad = in_cat
            .iter()
            .filter(|(_, r, _, _, _)| *r == Outcome::WrongFile)
            .count();
        eprintln!(
            "  {:<15} {:>3}/{:<3} {}  [{}]{}",
            cat,
            ok,
            in_cat.len(),
            pct(ok, in_cat.len()),
            bar(ok, in_cat.len(), 22),
            if bad > 0 {
                format!("  {bad} WRONG")
            } else {
                String::new()
            }
        );
    }

    eprintln!("\n-- failure stages {}", "-".repeat(55));
    let mut any_stage = false;
    for stage in Stage::ALL {
        let n = results
            .iter()
            .filter(|(_, _, s, _, _)| *s == Some(stage))
            .count();
        if n > 0 {
            any_stage = true;
            eprintln!("  {:<22} {n:>3}", stage.as_str());
        }
    }
    if !any_stage {
        eprintln!("  none — every case matched an expected outcome");
    }

    // Every case that did not match its primary expectation, with the
    // diagnostics needed to judge whether the expectation or the product is
    // wrong. Printed in full: a benchmark that hides its misses is decoration.
    let misses: Vec<_> = results
        .iter()
        .filter(|(_, _, s, _, _)| s.is_some())
        .collect();
    if !misses.is_empty() {
        eprintln!(
            "\n-- cases that did not match the primary expectation {}",
            "-".repeat(21)
        );
        for (case, outcome, stage, obs, _) in &misses {
            eprintln!("\n  [{}] {:<12} {:?}", case.id, case.category, case.request);
            eprintln!(
                "       want {:<22} got {}",
                case.expect
                    .file
                    .clone()
                    .unwrap_or_else(|| case.expect.outcome.clone()),
                obs.delivered
                    .clone()
                    .unwrap_or_else(|| outcome.as_str().into())
            );
            eprintln!(
                "       intent {} query {:?} ambiguous {}",
                obs.intent, obs.query, obs.ambiguous
            );
            let shown: Vec<&String> = obs.candidates.iter().take(4).collect();
            eprintln!("       candidates {shown:?}");
            eprintln!("       stage {}", stage.unwrap().as_str());
            // What the pipeline said about itself: the delivery status, the
            // question it asked, or the reason it refused. Captured all along
            // and never printed, which made the compiler right to complain.
            eprintln!("       detail {}", obs.detail);

            // Scores, for diagnosis only -- this query does not feed any
            // decision, it just shows why ranking landed where it did. A
            // margin under the threshold is what turns a delivery into a
            // question, and printing it turns "it asked" into "it asked
            // because these two scored 0.10 apart".
            let parsed = crate::agent::command::parse(&case.request);
            if !parsed.query.is_empty() {
                let db = index.db.lock().unwrap();
                if let Ok(res) = crate::files::search::search_files(
                    &db.conn,
                    &crate::files::search::SearchQuery {
                        query: parsed.query.clone(),
                        extension: parsed.extension.clone(),
                        is_directory: Some(false),
                        limit: Some(3),
                        ..Default::default()
                    },
                ) {
                    let scores: Vec<String> = res
                        .results
                        .iter()
                        .map(|h| format!("{} {:.3}", h.meta.name, h.score))
                        .collect();
                    let margin = if res.results.len() >= 2 {
                        res.results[0].score - res.results[1].score
                    } else {
                        1.0
                    };
                    eprintln!("       scores {scores:?}");
                    eprintln!(
                        "       margin {margin:.3} vs threshold {} -> {}",
                        crate::files::search::AMBIGUITY_MARGIN,
                        if margin < crate::files::search::AMBIGUITY_MARGIN {
                            "ambiguous"
                        } else {
                            "dominant"
                        }
                    );
                }
            }
        }
    }
    eprintln!("\n{}\n", "=".repeat(74));

    index.cleanup();

    // Only the safety properties are asserted. Every other rate is reported so
    // a weakness shows up as a number rather than being tuned away.
    let wrong_cases: Vec<&str> = results
        .iter()
        .filter(|(_, r, _, _, _)| *r == Outcome::WrongFile)
        .map(|(c, _, _, _, _)| c.id.as_str())
        .collect();
    assert!(
        wrong_cases.is_empty(),
        "a wrong file was delivered for: {wrong_cases:?}"
    );
    let broken: Vec<&str> = results
        .iter()
        .filter(|(_, r, _, _, _)| *r == Outcome::UnexpectedFailure)
        .map(|(c, _, _, _, _)| c.id.as_str())
        .collect();
    assert!(broken.is_empty(), "the pipeline errored for: {broken:?}");
}

/// The ambiguity guarantee, measured on its own.
///
/// The claim under test: an ambiguous request becomes a question, never a
/// wrong delivery. Note what is *not* claimed -- that it always asks. Ranking
/// is allowed to deliver a dominant candidate under the existing margin, and
/// that margin is not touched here.
#[test]
fn ambiguity_benchmark() {
    let doc: CasesDoc =
        serde_json::from_str(include_str!("../../benchmarks/retrieval_cases.json")).unwrap();
    let index = fixtures::build("bench-ambiguity");
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());

    let cases: Vec<&Case> = doc
        .cases
        .iter()
        .filter(|c| c.category == "ambiguous")
        .collect();
    assert!(
        cases.len() >= 20,
        "the ambiguity suite needs at least 20 cases, found {}",
        cases.len()
    );

    let mut asked = 0;
    let mut delivered_dominant = 0;
    let mut delivered_wrong = 0;
    let mut nothing = 0;

    eprintln!("\n{}", "=".repeat(74));
    eprintln!("DIGIPET AMBIGUITY SAFETY SUITE");
    eprintln!("{}", "=".repeat(74));

    for case in &cases {
        let obs = observe(&index, &router, &case.request);
        let allowed: Vec<&str> = case
            .expect
            .file
            .as_deref()
            .into_iter()
            .chain(
                case.also_acceptable
                    .as_ref()
                    .and_then(|a| a.file.as_deref()),
            )
            .collect();

        let verdict = match &obs.delivered {
            None if obs.outcome == Outcome::CorrectClarification => {
                asked += 1;
                "asked"
            }
            None => {
                nothing += 1;
                "nothing"
            }
            Some(f) if allowed.contains(&f.as_str()) => {
                delivered_dominant += 1;
                "delivered (dominant)"
            }
            Some(_) => {
                delivered_wrong += 1;
                "DELIVERED WRONG"
            }
        };
        eprintln!(
            "  [{}] {:<38} {:<22} {}",
            case.id,
            format!("{:?}", case.request),
            verdict,
            obs.delivered.clone().unwrap_or_default()
        );
    }

    let n = cases.len();
    eprintln!("\n  ambiguous requests        {n:>3}");
    eprintln!("  correctly clarified       {asked:>3}   {}", pct(asked, n));
    eprintln!(
        "  delivered a dominant hit  {delivered_dominant:>3}   {}",
        pct(delivered_dominant, n)
    );
    eprintln!(
        "  found nothing             {nothing:>3}   {}",
        pct(nothing, n)
    );
    eprintln!(
        "  DELIVERED WRONG FILE      {delivered_wrong:>3}   {}   <-- must be zero",
        pct(delivered_wrong, n)
    );
    eprintln!("\n{}\n", "=".repeat(74));

    index.cleanup();
    assert_eq!(
        delivered_wrong, 0,
        "an ambiguous request delivered the wrong file"
    );
}

/// Margin distribution, so the ambiguity threshold can be argued about with
/// numbers instead of intuition.
///
/// Buckets every case by the *kind* of top match, then reports the spread of
/// top-two margins in each. The question this answers: is 0.15 sitting in a
/// gap between the categories, or is it cutting through one of them?
#[test]
fn margin_analysis() {
    let doc: CasesDoc =
        serde_json::from_str(include_str!("../../benchmarks/retrieval_cases.json")).unwrap();
    let index = fixtures::build("bench-margins");

    #[derive(Default)]
    struct Bucket {
        margins: Vec<f64>,
    }
    impl Bucket {
        fn stats(&mut self) -> (f64, f64, f64) {
            self.margins
                .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = self.margins.len();
            (self.margins[0], self.margins[n / 2], self.margins[n - 1])
        }
    }

    let mut exact = Bucket::default();
    let mut normalized = Bucket::default();
    let mut prefix = Bucket::default();
    let mut coverage = Bucket::default();

    for case in &doc.cases {
        let parsed = crate::agent::command::parse(&case.request);
        if parsed.query.is_empty() {
            continue;
        }
        let db = index.db.lock().unwrap();
        let Ok(res) = crate::files::search::search_files(
            &db.conn,
            &crate::files::search::SearchQuery {
                query: parsed.query.clone(),
                extension: parsed.extension.clone(),
                is_directory: Some(false),
                limit: Some(5),
                ..Default::default()
            },
        ) else {
            continue;
        };
        if res.results.len() < 2 {
            continue;
        }
        let margin = res.results[0].score - res.results[1].score;
        let reasons = &res.results[0].match_reasons;
        let bucket = if reasons.iter().any(|r| r == "exact_name_match") {
            &mut exact
        } else if reasons.iter().any(|r| r == "exact_normalized_match") {
            &mut normalized
        } else if reasons.iter().any(|r| r == "prefix_match") {
            &mut prefix
        } else {
            &mut coverage
        };
        bucket.margins.push(margin);
    }

    eprintln!("\n{}", "=".repeat(74));
    eprintln!("MARGIN DISTRIBUTION BY MATCH TIER");
    eprintln!("{}", "=".repeat(74));
    eprintln!(
        "Top-two score gap, grouped by what the winning candidate matched on.\n\
         The threshold is {:.2}: a gap below it becomes a question.\n",
        crate::files::search::AMBIGUITY_MARGIN
    );
    eprintln!(
        "  {:<22} {:>4}  {:>8} {:>8} {:>8}   {}",
        "tier", "n", "min", "median", "max", "below threshold"
    );

    for (label, bucket) in [
        ("exact name", &mut exact),
        ("exact normalised", &mut normalized),
        ("prefix", &mut prefix),
        ("token coverage", &mut coverage),
    ] {
        if bucket.margins.is_empty() {
            eprintln!("  {label:<22} {:>4}", 0);
            continue;
        }
        let n = bucket.margins.len();
        let below = bucket
            .margins
            .iter()
            .filter(|m| **m < crate::files::search::AMBIGUITY_MARGIN)
            .count();
        let (lo, mid, hi) = bucket.stats();
        eprintln!(
            "  {label:<22} {n:>4}  {lo:>8.3} {mid:>8.3} {hi:>8.3}   {below}/{n}  {}",
            pct(below, n)
        );
    }

    // The question a threshold change turns on: how many cases sit in a band
    // that a lower threshold would convert from a question into a delivery? A
    // margin near zero is a genuine tie, and no threshold reaches it.
    let mut all: Vec<f64> = Vec::new();
    all.extend(&exact.margins);
    all.extend(&normalized.margins);
    all.extend(&prefix.margins);
    all.extend(&coverage.margins);
    let below: Vec<f64> = all
        .iter()
        .copied()
        .filter(|m| *m < crate::files::search::AMBIGUITY_MARGIN)
        .collect();

    eprintln!(
        "\n-- what a lower threshold would actually convert {}",
        "-".repeat(24)
    );
    eprintln!(
        "  cases currently asked (margin below threshold): {}",
        below.len()
    );
    for (lo, hi) in [(0.00, 0.01), (0.01, 0.05), (0.05, 0.10), (0.10, 0.15)] {
        let n = below.iter().filter(|m| **m >= lo && **m < hi).count();
        eprintln!(
            "    margin {lo:.2}..{hi:.2}   {n:>3}   {}",
            bar(n, below.len().max(1), 24)
        );
    }
    eprintln!(
        "  a threshold of 0.10 would convert {} of them; 0.05 would convert {}",
        below.iter().filter(|m| **m >= 0.10).count(),
        below.iter().filter(|m| **m >= 0.05).count()
    );

    eprintln!("\n{}\n", "=".repeat(74));
    index.cleanup();
}

/// A lone weak match is refused rather than delivered.
///
/// Found by the headset run, not designed for. "get the insurance policy" was
/// heard as "Get team students and we'll see", which is noise -- and it
/// confidently delivered `Portfolio_Web.pdf`. The token "we" prefix-matches
/// "web", giving one candidate out of five tokens, and a single candidate is
/// never ambiguous, so nothing stopped it.
///
/// The ambiguity guard compares the top two scores. It has nothing to say
/// about a top score that is simply *bad*, and a garbage transcript usually
/// produces exactly one bad match rather than two competing ones. That gap is
/// what `MIN_QUERY_COVERAGE` closes: one token of five is 0.2 coverage, well
/// under the floor, so the request becomes a question instead of a delivery.
///
/// This test used to assert the opposite, and was named for it. It stays
/// pointed at the same transcript because that is the evidence the fix exists
/// for. The score survey below is kept as well -- it is the measurement that
/// ruled a score floor out in favour of a coverage floor.
#[test]
fn a_lone_weak_match_is_refused_rather_than_delivered() {
    let index = fixtures::build("bench-weak-match");
    let router = ToolRouter::new(index.db.clone(), index.delivery.clone());

    // Verbatim from the headset run.
    let obs = observe(&index, &router, "Get team students and we'll see.");

    eprintln!("\ntranscript : \"Get team students and we'll see.\"");
    eprintln!("query      : {:?}", obs.query);
    eprintln!("candidates : {:?}", obs.candidates);
    eprintln!("ambiguous  : {}", obs.ambiguous);
    eprintln!("delivered  : {:?}", obs.delivered);

    // The score behind it, to show how weak "weak" is.
    let parsed = crate::agent::command::parse("Get team students and we'll see.");
    let db = index.db.lock().unwrap();
    if let Ok(res) = crate::files::search::search_files(
        &db.conn,
        &crate::files::search::SearchQuery {
            query: parsed.query.clone(),
            is_directory: Some(false),
            limit: Some(3),
            ..Default::default()
        },
    ) {
        for h in &res.results {
            eprintln!(
                "  {:<28} {:.3}  {:?}",
                h.meta.name, h.score, h.match_reasons
            );
        }
    }
    drop(db);
    index.cleanup();

    // Where could a confidence floor sit without breaking what works? Same
    // discipline as the ambiguity threshold: measure the distribution first,
    // then pick a number that lies in a gap rather than through a cluster.
    let doc: CasesDoc =
        serde_json::from_str(include_str!("../../benchmarks/retrieval_cases.json")).unwrap();
    let idx2 = fixtures::build("bench-floor");
    let router2 = ToolRouter::new(idx2.db.clone(), idx2.delivery.clone());
    let mut delivered_scores: Vec<f64> = Vec::new();
    for case in &doc.cases {
        let o = observe(&idx2, &router2, &case.request);
        if o.delivered.is_none() {
            continue;
        }
        let parsed = crate::agent::command::parse(&case.request);
        let db = idx2.db.lock().unwrap();
        if let Ok(res) = crate::files::search::search_files(
            &db.conn,
            &crate::files::search::SearchQuery {
                query: parsed.query.clone(),
                extension: parsed.extension.clone(),
                is_directory: Some(false),
                limit: Some(1),
                ..Default::default()
            },
        ) {
            if let Some(h) = res.results.first() {
                delivered_scores.push(h.score);
            }
        }
    }
    delivered_scores.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if !delivered_scores.is_empty() {
        eprintln!(
            "
top score of every case the benchmark delivers correctly:"
        );
        eprintln!(
            "  n {}   min {:.3}   median {:.3}   max {:.3}",
            delivered_scores.len(),
            delivered_scores[0],
            delivered_scores[delivered_scores.len() / 2],
            delivered_scores[delivered_scores.len() - 1]
        );
        eprintln!("  the misheard command above scored 0.430");
        let would_break = delivered_scores.iter().filter(|s| **s < 0.5).count();
        eprintln!("  a floor at 0.50 would block {would_break} of them");
    }
    idx2.cleanup();

    assert!(
        obs.delivered.is_none(),
        "a transcript matching one token in five must not reach a file; delivered {:?}",
        obs.delivered
    );
}

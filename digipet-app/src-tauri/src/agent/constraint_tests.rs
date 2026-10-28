//! Tests for the constraint guard.
//!
//! The question every one of these answers: **can a mistaken or malicious
//! model output drop something the user said and still cause a file action?**
//! The answer has to be no, and it has to be no without the guard becoming so
//! eager that ordinary requests start asking pointless questions.
//!
//! Both halves matter. A guard that rejects everything is safe and useless.

#![cfg(test)]

use super::constraint::{check, has_temporal, Lost};
use super::models::{
    AgentAction, CreateDeliveryArgs, SearchFilesArgs, ToolCall,
};
use crate::delivery::models::{DeliveryDestination, DeliveryOperation};

/// A search the way a model that dropped the constraint would emit it.
fn search(query: &str) -> AgentAction {
    AgentAction::ToolCall {
        call: ToolCall::SearchFiles(SearchFilesArgs {
            query: query.into(),
            ..Default::default()
        }),
    }
}

/// A search that kept the constraint.
fn search_after(query: &str, after: i64) -> AgentAction {
    AgentAction::ToolCall {
        call: ToolCall::SearchFiles(SearchFilesArgs {
            query: query.into(),
            modified_after: Some(after),
            ..Default::default()
        }),
    }
}

// ------------------------------------------------------------------- 1, 2, 3
// The demonstrated failure, and its siblings.

#[test]
fn a_dropped_temporal_constraint_is_rejected() {
    for request in [
        "Get my latest resume.",
        "Find the presentation I edited yesterday.",
        "Get the PDF I changed this morning.",
        "Get my newest budget.",
        "Find the screenshot from last week.",
        "Bring me the report I finished a few days ago.",
        "Find the forecast from last month.",
        "Get the file I was working on before lunch.",
        "Find the notes from around 3 pm.",
        "Get the thing I saved just now.",
    ] {
        assert_eq!(
            check(request, &search("resume")),
            Err(Lost::Temporal),
            "must not act on a request whose timing it dropped: {request}"
        );
    }
}

/// The exact case that shipped a wrong file.
#[test]
fn the_gemini_failure_is_now_refused() {
    // Verbatim from intent_results_cloud_gemini-3_5-flash-lite.json, T01:
    // query "resume", no bounds. It delivered Resume.pdf; the user asked for
    // the latest, which is Resume_2026.pdf.
    assert_eq!(
        check("Get my latest resume.", &search("resume")),
        Err(Lost::Temporal)
    );
}

// ------------------------------------------------------------------- 4, 5, 6
// And it must not cry wolf.

#[test]
fn ordinary_requests_are_untouched() {
    for request in [
        "Get my resume.",
        "Find my bibliography.",
        "Fetch the project report.",
        // The traps named in the brief: these read as names, not dates.
        "Get my new resume.",
        "Bring me the final thesis.",
        "Get the project report.",
        "Find my reading list.",
        // "last" and "this" alone are not times.
        "Get the last one.",
        "Find this file.",
        // "am" as a verb must not read as a clock time.
        "I am looking for my resume.",
    ] {
        assert_eq!(
            check(request, &search("resume")),
            Ok(()),
            "must not interrupt an ordinary request: {request}"
        );
    }
}

#[test]
fn a_preserved_temporal_constraint_passes() {
    for request in ["Get my latest resume.", "Find my resume from yesterday."] {
        assert_eq!(
            check(request, &search_after("resume", 1_757_000_000)),
            Ok(()),
            "a search that carries the bound must proceed: {request}"
        );
    }

    // "the PDF I changed this morning" carries *two* constraints, and both
    // have to survive. A bound alone is not enough while the file type is
    // still on the floor -- which is why the query keeps `pdf` here.
    assert_eq!(
        check(
            "Get the PDF I changed this morning.",
            &search_after("pdf", 1_757_000_000)
        ),
        Ok(())
    );
}

#[test]
fn either_bound_satisfies_the_constraint() {
    let before = AgentAction::ToolCall {
        call: ToolCall::SearchFiles(SearchFilesArgs {
            query: "invoice".into(),
            modified_before: Some(1_757_000_000),
            ..Default::default()
        }),
    };
    assert_eq!(check("Find the invoice from last month.", &before), Ok(()));
}

// ---------------------------------------------------------------------- 7, 8
// Malformed and unsupported.

#[test]
fn a_temporal_request_answered_with_a_question_is_allowed_through() {
    // Asking is already the safe outcome; gating it would convert a good
    // answer into a refusal.
    let ask = AgentAction::NeedsClarification {
        message: "Which one?".into(),
        options: vec![],
    };
    assert_eq!(check("Get my latest resume.", &ask), Ok(()));

    let reply = AgentAction::Respond {
        message: "I could not find that.".into(),
    };
    assert_eq!(check("Get my latest resume.", &reply), Ok(()));
    assert_eq!(check("Get my latest resume.", &AgentAction::NoAction), Ok(()));
}

#[test]
fn an_unsupported_temporal_expression_still_demands_a_bound() {
    // DigiPet cannot map "before lunch" to a timestamp. That is precisely why
    // it must ask rather than proceed -- the guard does not need to understand
    // the phrase to know it was ignored.
    assert_eq!(
        check("Get the file I was working on before lunch.", &search("file")),
        Err(Lost::Temporal)
    );
}

// ------------------------------------------------------------------------- 10
// The adversarial case the brief calls for.

#[test]
fn limit_cannot_manufacture_confidence_on_a_temporal_request() {
    // A model asking for exactly one result is trying to present a single
    // confident answer. On a request whose timing it dropped, that is the
    // shape of the original bug, and it must be refused before the search runs.
    let narrowed = AgentAction::ToolCall {
        call: ToolCall::SearchFiles(SearchFilesArgs {
            query: "resume".into(),
            limit: Some(1),
            ..Default::default()
        }),
    };
    assert_eq!(
        check("Get my latest resume.", &narrowed),
        Err(Lost::Temporal),
        "limit must not buy a way past a dropped constraint"
    );
}

// ------------------------------------------------------------- destination
#[test]
fn a_destination_digipet_cannot_honour_is_refused_not_downgraded() {
    // A model proposing a normal search here would end with the file on the
    // desktop, which is not what was asked for.
    match check("Email my resume to my documents.", &search("resume")) {
        Err(Lost::Destination(_)) => {}
        other => panic!("expected a destination refusal, got {other:?}"),
    }

    // And it applies to the delivery itself, not only to the search that fed
    // it -- otherwise the constraint could be dropped one step later.
    let deliver = AgentAction::ToolCall {
        call: ToolCall::CreateDeliveryJob(CreateDeliveryArgs {
            file_id: "abc".into(),
            destination: DeliveryDestination::Desktop,
            operation: DeliveryOperation::Copy,
        }),
    };
    assert!(check("Move my resume to the trash.", &deliver).is_err());
}

/// The destination check inherits `command.rs`'s vocabulary, and inherits its
/// limits with it.
///
/// It fires on a *named* destination after a lead word — "to my documents",
/// "to the printer". It does not fire on "to my manager", because `manager` is
/// not a destination the parser knows. Recorded as a known gap rather than
/// papered over: widening it means widening `UNSUPPORTED_DESTINATIONS`, which
/// is a change to shared parsing behaviour and belongs in its own measured
/// pass.
#[test]
fn the_destination_check_only_knows_named_destinations() {
    assert_eq!(
        check("Email my resume to my manager.", &search("resume")),
        Ok(()),
        "documenting the gap: an unnamed destination is not detected"
    );
}

#[test]
fn the_desktop_is_not_an_unsupported_destination() {
    assert_eq!(check("Put my resume on my desktop.", &search("resume")), Ok(()));
}

// --------------------------------------------------------------- file type
#[test]
fn a_dropped_file_type_is_rejected_but_either_expression_satisfies_it() {
    let plain = search("resume");
    match check("Get my resume pdf.", &plain) {
        Err(Lost::Extension(e)) => assert_eq!(e, "pdf"),
        other => panic!("expected an extension refusal, got {other:?}"),
    }

    // The typed field satisfies it.
    let typed = AgentAction::ToolCall {
        call: ToolCall::SearchFiles(SearchFilesArgs {
            query: "resume".into(),
            extension: Some("pdf".into()),
            ..Default::default()
        }),
    };
    assert_eq!(check("Get my resume pdf.", &typed), Ok(()));

    // So does keeping the word in the query, since search matches it against
    // the name. Rejecting that would be pedantry rather than safety.
    assert_eq!(check("Get my resume pdf.", &search("resume pdf")), Ok(()));
}

// ------------------------------------------------------ the detector itself
#[test]
fn the_temporal_detector_is_conservative() {
    for yes in [
        "latest", "newest", "yesterday", "today", "tonight", "recently",
        "two days ago", "this morning", "last week", "most recent",
        "around 3 pm", "at 5pm", "just now",
    ] {
        assert!(has_temporal(yes), "should read as temporal: {yes}");
    }
    for no in [
        "new resume", "final report", "project report", "the last one",
        "this file", "I am here", "a spam folder", "diagram",
        "resume", "my portfolio", "reading list",
    ] {
        assert!(!has_temporal(no), "should NOT read as temporal: {no}");
    }
}

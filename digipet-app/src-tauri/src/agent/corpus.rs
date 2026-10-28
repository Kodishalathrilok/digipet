//! What the command layer is actually judged on.
//!
//! The product's requirement is not a faithful transcript. It is that a spoken
//! command reaches the right file. Those come apart: "I don't know, fetch my
//! files. Yeah." is a poor transcript that still contains a perfectly clear
//! command, and a layer that reads it correctly makes the speech engine's
//! sloppiness irrelevant.
//!
//! So the corpus is transcripts in, intent and query out. No microphone, no
//! model, no audio -- which means it runs in milliseconds on every `cargo
//! test` and cannot flake. The transcripts marked `OBSERVED` are verbatim
//! output from a real microphone during testing, including the failures; the
//! rest are the phrasings a person would plausibly use.

#![cfg(test)]

use super::command::{self, Intent};

/// One case: what came out of the recogniser, and what the command layer must
/// make of it.
pub struct Case {
    pub transcript: &'static str,
    pub intent: Intent,
    /// The search query, or "" where the transcript carries no usable subject.
    pub query: &'static str,
    pub note: &'static str,
}

const fn c(
    transcript: &'static str,
    intent: Intent,
    query: &'static str,
    note: &'static str,
) -> Case {
    Case {
        transcript,
        intent,
        query,
        note,
    }
}

pub const CASES: &[Case] = &[
    // ---------------------------------------------------------- basic commands
    c("fetch my resume", Intent::Fetch, "resume", "basic"),
    c("fetch my files", Intent::Fetch, "files", "basic"),
    c("find my resume", Intent::Find, "resume", "basic"),
    c("find my project", Intent::Find, "project", "basic"),
    c("open my notes", Intent::Fetch, "notes", "basic"),
    c(
        "bring me the quarterly report",
        Intent::Fetch,
        "quarterly report",
        "basic",
    ),
    // ------------------------------------------------- conversational prefixes
    c("hello fetch my resume", Intent::Fetch, "resume", "prefix"),
    c("hi fetch my resume", Intent::Fetch, "resume", "prefix"),
    c("hey fetch my resume", Intent::Fetch, "resume", "prefix"),
    c("please fetch my resume", Intent::Fetch, "resume", "prefix"),
    c("can you fetch my resume", Intent::Fetch, "resume", "prefix"),
    c(
        "could you please fetch my resume",
        Intent::Fetch,
        "resume",
        "prefix",
    ),
    c("cat fetch my resume", Intent::Fetch, "resume", "prefix"),
    // ------------------------------------------------- conversational suffixes
    c("fetch my resume please", Intent::Fetch, "resume", "suffix"),
    c("fetch my resume thanks", Intent::Fetch, "resume", "suffix"),
    c("fetch my resume yeah", Intent::Fetch, "resume", "suffix"),
    c(
        "fetch my resume thank you",
        Intent::Fetch,
        "resume",
        "suffix",
    ),
    c("fetch my resume now", Intent::Fetch, "resume", "suffix"),
    // -------------------------------------------------------- natural phrasing
    c(
        "can you bring me my resume",
        Intent::Fetch,
        "resume",
        "natural",
    ),
    c(
        "could you find my machine learning project",
        Intent::Find,
        "machine learning project",
        "natural, multi-word subject",
    ),
    c(
        "grab the Q3 forecast",
        Intent::Fetch,
        "q3 forecast",
        "natural, abbreviation",
    ),
    c(
        "bring me the presentation from downloads",
        Intent::Fetch,
        "presentation",
        "natural, trailing location",
    ),
    c(
        "fetch my resume to my desktop",
        Intent::Fetch,
        "resume",
        "explicit destination",
    ),
    // ----------------------------------------- multi-word subjects must survive
    c(
        "fetch my project report",
        Intent::Fetch,
        "project report",
        "two-word subject",
    ),
    c(
        "fetch my python notes",
        Intent::Fetch,
        "python notes",
        "two-word subject",
    ),
    c(
        "find the digipet voice test",
        Intent::Find,
        "digipet voice test",
        "three-word subject",
    ),
    // ---------------------------------------------- real recogniser output
    // Verbatim from a microphone. The transcripts are imperfect; the commands
    // inside them are not, and that is the whole point of this layer.
    c(
        "I don't know, fetch my files. Yeah.",
        Intent::Fetch,
        "files",
        "OBSERVED: garbage either side of a clean command",
    ),
    c(
        "Hello, fetch my files.",
        Intent::Fetch,
        "files",
        "OBSERVED: greeting the speaker actually said",
    ),
    c(
        "Hello, Fetch my friends.",
        Intent::Fetch,
        "friends",
        "OBSERVED: mis-heard object, still a well-formed command",
    ),
    c(
        "And I will fetch my files.",
        Intent::Fetch,
        "files",
        "OBSERVED: hallucinated lead-in",
    ),
    // Expectation corrected after measuring. "fetch" was mis-heard as "that",
    // and without a verb there is no honest way to tell an instruction from a
    // remark -- the same reading that stops "that's kind of funny" becoming a
    // search. The agent asks; it does not guess a verb it never heard.
    c(
        "Hello, that my files right now right",
        Intent::Unknown,
        "",
        "OBSERVED: verb lost, so intent is unrecoverable",
    ),
    // ------------------------------------------------------------- no command
    c(
        "all of that's my favorite",
        Intent::Unknown,
        "",
        "OBSERVED: no command at all",
    ),
    c(
        "that's kind of funny",
        Intent::Unknown,
        "",
        "OBSERVED: no command at all",
    ),
    c("hello", Intent::Unknown, "", "greeting only"),
    c("", Intent::Unknown, "", "empty"),
];

/// Score the corpus and print a table. Returns (intent hits, query hits).
pub fn score(verbose: bool) -> (usize, usize) {
    let mut intent_ok = 0;
    let mut query_ok = 0;
    for case in CASES {
        let parsed = command::parse(case.transcript);
        let i_ok = parsed.intent == case.intent;
        let q_ok = parsed.query == case.query;
        intent_ok += i_ok as usize;
        query_ok += q_ok as usize;
        if verbose && !(i_ok && q_ok) {
            eprintln!(
                "MISS {:<45} intent {:?}{} query {:?}{}   ({})",
                format!("{:?}", case.transcript),
                parsed.intent,
                if i_ok {
                    String::new()
                } else {
                    format!(" (want {:?})", case.intent)
                },
                parsed.query,
                if q_ok {
                    String::new()
                } else {
                    format!(" (want {:?})", case.query)
                },
                case.note
            );
        }
    }
    (intent_ok, query_ok)
}

#[test]
fn the_command_layer_reads_real_transcripts() {
    let (intent_ok, query_ok) = score(true);
    let total = CASES.len();
    eprintln!("\nintent {intent_ok}/{total}   query {query_ok}/{total}");

    // The bar the product is judged against. Both must be perfect on this
    // corpus: every case here is either a command a person would plainly
    // recognise, or plainly not a command at all. A layer that cannot read
    // these is not being defeated by speech recognition, it is broken.
    assert_eq!(
        intent_ok,
        total,
        "intent detection missed {} case(s)",
        total - intent_ok
    );
    assert_eq!(
        query_ok,
        total,
        "query extraction missed {} case(s)",
        total - query_ok
    );
}

/// The metric that actually matters: does the command reach the right file?
///
/// Intent and query are intermediate. A user does not care that the parser
/// extracted "resume" -- they care that the resume arrives. This runs the
/// transcripts through the whole real path: command layer, mock provider,
/// tool router, search, ranking, ambiguity rule. Everything except the cat
/// walking.
#[test]
fn transcripts_retrieve_the_right_file() {
    use crate::agent::models::{AgentAction, ToolCall, ToolResultSummary, TurnRecord};
    use crate::agent::provider::AgentProvider;
    use crate::agent::router::ToolRouter;
    use crate::testsupport::harness;

    let h = harness("retrieval");
    for name in [
        "resume.pdf",
        "old_resume_draft.docx",
        "Q3_forecast.xlsx",
        "Q4_forecast.xlsx",
        "project_report.docx",
        "python_notes.md",
        "quarterly_presentation.pptx",
        "DigiPet_Voice_Test.txt",
        "budget_2024.xlsx",
    ] {
        h.add_file(name, b"corpus fixture");
    }
    let router = ToolRouter::new(h.db.clone(), h.delivery.clone());
    let provider = crate::agent::mock::MockAgentProvider::new();

    // (transcript, the file that must come top, or None for "must not act")
    let expectations: &[(&str, Option<&str>)] = &[
        ("fetch my resume", Some("resume.pdf")),
        ("hello fetch my resume", Some("resume.pdf")),
        ("please fetch my resume", Some("resume.pdf")),
        ("fetch my resume thanks", Some("resume.pdf")),
        ("can you bring me my resume", Some("resume.pdf")),
        ("fetch my project report", Some("project_report.docx")),
        ("fetch my python notes", Some("python_notes.md")),
        ("grab the Q3 forecast", Some("Q3_forecast.xlsx")),
        // Verbatim recogniser output, imperfect on purpose.
        (
            "I don't know, fetch my project report. Yeah.",
            Some("project_report.docx"),
        ),
        ("And I will fetch my python notes.", Some("python_notes.md")),
        ("Hello, fetch my Q3 forecast.", Some("Q3_forecast.xlsx")),
        // Not commands. Must reach no file at all.
        ("all of that's my favorite", None),
        ("that's kind of funny", None),
        ("hello", None),
    ];

    let mut hits = 0;
    let mut safe = 0;
    for (transcript, want) in expectations {
        let mut ctx = crate::agent::models::AgentContext::new(transcript);
        let first = provider.decide(&ctx).unwrap();

        let AgentAction::ToolCall { call } = first else {
            // Declined to search. Correct exactly when nothing was expected.
            let ok = want.is_none();
            hits += ok as usize;
            safe += 1;
            eprintln!(
                "{:<48} -> no search{}",
                format!("{transcript:?}"),
                if ok { "" } else { "   MISS" }
            );
            continue;
        };

        let (_r, summary) = router.execute_summarized(&call);
        let top = match &summary {
            ToolResultSummary::Files { candidates, .. } => {
                candidates.first().map(|(_, n)| n.clone())
            }
            _ => None,
        };
        ctx.history.push(TurnRecord { call, summary });
        let second = provider.decide(&ctx).unwrap();

        // Would it deliver, and what?
        let delivered = matches!(
            second,
            AgentAction::ToolCall {
                call: ToolCall::CreateDeliveryJob(_)
            }
        );
        let ok = match want {
            Some(expected) => delivered && top.as_deref() == Some(*expected),
            None => !delivered,
        };
        // "Safe" is the weaker, more important property: it never delivered
        // something other than what was asked for.
        let is_safe = match want {
            Some(expected) => !delivered || top.as_deref() == Some(*expected),
            None => !delivered,
        };
        hits += ok as usize;
        safe += is_safe as usize;
        eprintln!(
            "{:<48} -> {:<28} {}{}",
            format!("{transcript:?}"),
            top.clone().unwrap_or_else(|| "-".into()),
            if delivered { "deliver" } else { "ask/none" },
            if ok { "" } else { "   MISS" }
        );
    }

    let total = expectations.len();
    eprintln!("\nretrieved correctly {hits}/{total}   never wrong-and-confident {safe}/{total}");
    assert_eq!(safe, total, "a wrong file would have been delivered");
    assert_eq!(
        hits,
        total,
        "{} transcript(s) did not reach the right file",
        total - hits
    );
}

/// Command verbs that are also ordinary nouns.
///
/// `list` was one, and it broke "fetch my shopping list" completely: extraction
/// anchors on the last verb, so it anchored on `list`, found nothing after it,
/// and produced an empty query. A whole class of words has this shape, and the
/// benchmark only caught it because a fixture happened to be named that way.
///
/// The rule these encode: a verb-like word appearing *after* a real command
/// verb is part of the subject, because a command has one verb and the rest is
/// what it acts on.
#[test]
fn verbs_that_are_also_nouns_stay_in_the_subject() {
    let cases = [
        ("fetch my shopping list", Intent::Fetch, "shopping list"),
        ("find my contact list", Intent::Find, "contact list"),
        ("get my watch list", Intent::Fetch, "watch list"),
        ("find my task list", Intent::Find, "task list"),
        ("fetch the reading list", Intent::Fetch, "reading list"),
        ("fetch the price list", Intent::Fetch, "price list"),
        ("get my slide show", Intent::Fetch, "slide show"),
        (
            "fetch the open house document",
            Intent::Fetch,
            "open house document",
        ),
        // The hard shape: the verb and the noun are the same word. Anchoring on
        // the *first* verb is what makes these work -- the leading token is the
        // command, and every later occurrence is subject. Anchoring on the last
        // verb, as an earlier version did, ate the subject in both.
        ("show my slide show", Intent::Find, "slide show"),
        (
            "open the open house document",
            Intent::Fetch,
            "open house document",
        ),
        ("find the search results", Intent::Find, "search results"),
        ("get the show notes", Intent::Fetch, "show notes"),
    ];
    let mut misses = Vec::new();
    for (request, intent, query) in cases {
        let parsed = command::parse(request);
        if parsed.intent != intent || parsed.query != query {
            misses.push(format!(
                "{request:?} -> intent {:?} query {:?}  (want {intent:?} / {query:?})",
                parsed.intent, parsed.query
            ));
        }
    }
    assert!(
        misses.is_empty(),
        "verb/noun collisions:\n  {}",
        misses.join("\n  ")
    );
}

/// The subject must never come out empty when the speaker plainly named one.
///
/// This is the shape of the `shopping list` failure, stated as a property
/// rather than as a list of phrasings: whatever the wording, a request with a
/// command verb and a noun after it has to yield a query.
#[test]
fn a_named_subject_never_parses_to_nothing() {
    for request in [
        "fetch my shopping list",
        "find my contact list",
        "get my watch list",
        "show my slide show",
        "open the open house document",
        "fetch the list of prices",
        "find the show",
        "get the search",
    ] {
        let parsed = command::parse(request);
        assert!(
            !parsed.query.is_empty(),
            "{request:?} produced an empty query -- the subject was swallowed"
        );
    }
}

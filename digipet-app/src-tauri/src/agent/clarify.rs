//! Answering the question the cat just asked.
//!
//! When a search cannot choose, the agent asks which file was meant. Before
//! this module existed the question was rhetorical: the answer arrived as a
//! brand-new request, `AgentContext` was rebuilt from scratch, and typing
//! "Resume(2)" started a fresh search for a file called *Resume(2)*.
//!
//! What was lost was never the *question* -- it was the candidate list. The
//! engine had `(file_id, name)` pairs in hand when it decided to ask, and threw
//! the ids away, keeping only display names for the message. So the follow-up
//! had nothing to be matched against.
//!
//! Two rules shape everything here.
//!
//! **Only a unique match counts.** An answer that fits two candidates, or none,
//! leaves the question standing. Guessing between two files is the exact
//! failure the clarification exists to prevent, and an answer the system did
//! not understand must never become a delivery.
//!
//! **The answer never names a file.** Resolution returns an *index* into the
//! candidate list the agent itself produced, and the caller turns that into the
//! opaque `file_id` it already held. Nothing the user types reaches the
//! filesystem as a path, so the tool boundary is exactly where it was.

use std::time::{Duration, Instant};

use super::command::Intent;

/// How long a question stays answerable.
///
/// A pending clarification is conversational state, and conversations end. If
/// the user wanders off and comes back twenty minutes later, their next
/// sentence is a new request, not a late answer to a question they have
/// forgotten being asked.
pub const PENDING_TTL: Duration = Duration::from_secs(180);

/// One file the user is being asked to choose between.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// Opaque, and the only thing that ever reaches the router.
    pub file_id: String,
    /// The filename as the user would recognise it.
    pub name: String,
    /// The containing folder's *label* -- "Downloads", not a path.
    ///
    /// Two files can share a display name, and once DigiPet has delivered
    /// anything they routinely do: the copy on the Desktop and the original in
    /// Downloads are both called `Resume.pdf`. The folder is then the only
    /// thing that tells them apart, and `FileMeta.parent_display` already
    /// exists to carry exactly this, documented as display-only and never
    /// accepted back as input.
    pub folder: String,
}

/// A question the agent asked and has not had answered.
#[derive(Debug, Clone)]
pub struct Pending {
    pub candidates: Vec<Candidate>,
    /// What the original request was trying to do. A clarified `find` still
    /// only reports; it does not quietly become a fetch.
    pub intent: Intent,
    pub asked_at: Instant,
    /// The candidate the user has already chosen, once they have chosen one.
    ///
    /// A `find` that has been narrowed to one file is **not finished**: it has
    /// answered "which one" and is waiting to be told whether to bring it.
    /// Until that arrives the task is still about this file, and the selection
    /// has to survive anything the user says in between.
    ///
    /// Its absence was the bug. `answer()` picked a candidate for a `find`,
    /// replied *say "get it" and I will bring it*, and dropped the pending on
    /// the way out -- so the very next message, including the "get it" the user
    /// had just been told to send, arrived with nothing selected and started
    /// over.
    pub selected: Option<Candidate>,
}

impl Pending {
    pub fn is_stale(&self) -> bool {
        self.asked_at.elapsed() > PENDING_TTL
    }

    /// A task that has chosen its file and is waiting to be told what to do
    /// with it, rather than one still asking which file is meant.
    pub fn is_resolved(&self) -> bool {
        self.selected.is_some()
    }

    /// Keep the task alive without changing what it is about.
    ///
    /// The TTL measures silence, not total elapsed time: a conversation in
    /// progress is not an abandoned one, and expiring mid-exchange is how a
    /// user loses a task they are actively working on.
    pub fn touch(&mut self) {
        self.asked_at = Instant::now();
    }
}

/// What a follow-up turned out to be.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resolution {
    /// Index into the candidate list.
    Picked(usize),
    /// Not an answer to this question -- it parsed as a fresh command.
    NewRequest,
    /// Meant as an answer, but it does not identify exactly one candidate.
    Unclear,
}

/// Words that carry no identifying signal in an answer.
///
/// Deliberately closed-class plus the handful of nouns people use to refer to a
/// list item ("option", "file", "number"). No filenames and no content words:
/// dropping one of those would be dropping the thing that identifies the file.
const ANSWER_FILLER: &[&str] = &[
    "the", "a", "an", "one", "that", "this", "it", "its", "please", "just", "my", "i", "want",
    "use", "take", "pick", "choose", "option", "file", "number", "item", "ok", "okay", "yes",
    // "in" only ever appears here as part of "the one in Downloads".
    "in", "from", "under",
];

/// Position words. Bare integers are parsed rather than tabulated, because the
/// candidate list can hold ten and a table would quietly stop working at six.
const ORDINAL_WORDS: &[(&str, usize)] = &[
    ("first", 0),
    ("1st", 0),
    ("second", 1),
    ("2nd", 1),
    ("third", 2),
    ("3rd", 2),
    ("fourth", 3),
    ("4th", 3),
    ("fifth", 4),
    ("5th", 4),
    ("sixth", 5),
    ("6th", 5),
    ("seventh", 6),
    ("7th", 6),
    ("eighth", 7),
    ("8th", 7),
    ("ninth", 8),
    ("9th", 8),
    ("tenth", 9),
    ("10th", 9),
];

/// A file extension the user might type but that carries no identity: every
/// candidate in a list of PDFs ends in `pdf`, so it must not be the thing that
/// distinguishes one. Stripped for the stem comparison in P2 only.
fn strip_extension(toks: &[String]) -> Vec<String> {
    const EXTENSIONS: &[&str] = &[
        "pdf", "docx", "doc", "xlsx", "xls", "pptx", "ppt", "txt", "md", "csv", "png", "jpg",
        "jpeg", "zip", "mp3", "mp4",
    ];
    match toks.split_last() {
        Some((last, rest)) if EXTENSIONS.contains(&last.as_str()) => rest.to_vec(),
        _ => toks.to_vec(),
    }
}

/// Lowercase, and treat every separator as a space.
///
/// `Resume(2).pdf`, `Resume_2026.pdf` and `resume 2026` all have to reduce to
/// comparable token streams, because a person answering a question types the
/// name the way it looks, not the way it is stored.
fn normalize(s: &str) -> Vec<String> {
    s.to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .map(|t| t.to_string())
        .collect()
}

/// Does an answer token identify this token of a candidate's name?
///
/// Words match on prefix, because people abbreviate: "final" for
/// "Resume_Final". **Numbers must match exactly.** Prefix-matching digits makes
/// "2" match "2026", which is how "Resume(2)" ended up selecting both
/// `Resume (2).pdf` and `Resume_2026.pdf` and resolving to neither -- a version
/// number is an identity, not a prefix.
fn token_hits(answer: &str, name_token: &str) -> bool {
    if answer.chars().all(|c| c.is_ascii_digit()) {
        return answer == name_token;
    }
    name_token.starts_with(answer)
}

fn without_filler(toks: &[String]) -> Vec<String> {
    toks.iter()
        .filter(|t| !ANSWER_FILLER.contains(&t.as_str()))
        .cloned()
        .collect()
}

/// Narrow the candidate set by a folder the answer names, if it names one.
///
/// Returns the surviving indices and the answer tokens with the folder word
/// removed, so "Resume.pdf in Downloads" reduces to "Resume.pdf" against only
/// the Downloads candidates. The folder is only ever *matched* against, never
/// echoed back or turned into a path.
fn narrow_by_folder(meaningful: &[String], pending: &Pending) -> (Vec<usize>, Vec<String>) {
    let all: Vec<usize> = (0..pending.candidates.len()).collect();
    // Only worth doing when the candidates actually sit in different folders.
    let mut folders: Vec<String> = pending
        .candidates
        .iter()
        .map(|c| c.folder.to_lowercase())
        .collect();
    folders.sort();
    folders.dedup();
    if folders.len() < 2 {
        return (all, meaningful.to_vec());
    }

    for (i, tok) in meaningful.iter().enumerate() {
        if !folders.iter().any(|f| f == tok) {
            continue;
        }
        let kept: Vec<usize> = (0..pending.candidates.len())
            .filter(|j| pending.candidates[*j].folder.eq_ignore_ascii_case(tok))
            .collect();
        if kept.is_empty() {
            continue;
        }
        let mut rest = meaningful.to_vec();
        rest.remove(i);
        return (kept, rest);
    }
    (all, meaningful.to_vec())
}

/// The one rule every tier obeys: resolve only on a unique hit.
fn only(hits: &[usize]) -> Option<usize> {
    match hits {
        [one] => Some(*one),
        _ => None,
    }
}

/// Interpret `answer` against the candidates the agent offered.
///
/// Tiers, in order, each resolving only when exactly one candidate survives:
///
/// ```text
///   folder     "in Downloads" narrows the set before anything else runs
///   P1  exact name       tokens equal the candidate's filename
///   P2  exact stem       tokens equal the filename minus its extension
///   P3  position         a bare integer, or "the second one"
///   P4  distinctive      contains every answer word, tie-broken by alignment
/// ```
///
/// Falling out of the bottom leaves the question standing. That is the whole
/// point: an answer the system cannot pin to one file must never become a
/// delivery, because a wrong delivery is the failure the question exists to
/// prevent.
pub fn resolve(answer: &str, pending: &Pending) -> Resolution {
    let toks = normalize(answer);
    if toks.is_empty() || pending.candidates.is_empty() {
        return Resolution::Unclear;
    }
    let meaningful_all = without_filler(&toks);

    // A folder named in the answer narrows everything that follows.
    let (scope, meaningful) = narrow_by_folder(&meaningful_all, pending);

    // The folder alone is an answer when it leaves exactly one candidate:
    // "the one in Downloads".
    if meaningful.is_empty() {
        return match only(&scope) {
            Some(i) if scope.len() < pending.candidates.len() => Resolution::Picked(i),
            // "that one", "yes please" -- meant as an answer, identifies nothing.
            _ => Resolution::Unclear,
        };
    }

    let name_tokens = |i: usize| normalize(&pending.candidates[i].name);

    // --- P1: the exact filename ------------------------------------------
    // The common case, and the one that was missing: typing what is on the
    // screen. Equality of the whole token sequence, so "Resume.pdf" matches
    // `Resume.pdf` and not `Resume (2).pdf`, which the old contains-all-tokens
    // pass could not distinguish.
    let exact: Vec<usize> = scope
        .iter()
        .copied()
        .filter(|i| name_tokens(*i) == meaningful)
        .collect();
    if let Some(i) = only(&exact) {
        return Resolution::Picked(i);
    }
    // Several files really are called the same thing. The folder above is the
    // way out, and the caller shows it; guessing here would be the bug.
    if exact.len() > 1 {
        return Resolution::Unclear;
    }

    // --- P2: the filename without its extension ---------------------------
    // "Resume" for `Resume.pdf`. The extension is stripped from both sides:
    // every candidate in a list of PDFs ends in `pdf`, so it identifies
    // nothing and must not be required.
    let bare = strip_extension(&meaningful);
    let stems: Vec<usize> = scope
        .iter()
        .copied()
        .filter(|i| strip_extension(&name_tokens(*i)) == bare)
        .collect();
    if let Some(i) = only(&stems) {
        return Resolution::Picked(i);
    }
    if stems.len() > 1 {
        return Resolution::Unclear;
    }

    // --- P3: position ------------------------------------------------------
    // Only when the answer is *nothing but* a position. "resume 2" has a name
    // in it and is a name answer; a bare "2" is a position.
    if meaningful.len() == 1 {
        let word = meaningful[0].as_str();
        let idx = if word == "last" {
            Some(pending.candidates.len() - 1)
        } else if let Some((_, i)) = ORDINAL_WORDS.iter().find(|(w, _)| *w == word) {
            Some(*i)
        } else {
            // Bare integers, one-based as displayed -- but only when the number
            // could actually *be* a position in this list. "the 2026 one" is a
            // year, not item 2026 of four, and reading it as a position stopped
            // it ever reaching the name tiers below.
            word.parse::<usize>()
                .ok()
                .filter(|n| (1..=pending.candidates.len()).contains(n))
                .map(|n| n - 1)
        };
        if let Some(i) = idx {
            return if i < pending.candidates.len() {
                Resolution::Picked(i)
            } else {
                // "the fourth one" against three candidates is a miss, not a
                // wrap-around to the first.
                Resolution::Unclear
            };
        }
    }

    // --- P4: a distinctive word -------------------------------------------
    // "the 2026 one", "final". A candidate matches when every meaningful word
    // of the answer appears in its name; requiring *all* of them is what picks
    // one file out of four resumes rather than all of them.
    let hits: Vec<usize> = scope
        .iter()
        .copied()
        .filter(|i| {
            let hay = name_tokens(*i);
            meaningful
                .iter()
                .all(|t| hay.iter().any(|h| token_hits(t, h)))
        })
        .collect();

    if let Some(i) = only(&hits) {
        return Resolution::Picked(i);
    }

    if hits.is_empty() {
        // Nothing matched. If it reads as a command, the user moved on rather
        // than answering, and the question should be abandoned.
        let parsed = super::command::parse(answer);
        return if matches!(parsed.intent, Intent::Fetch | Intent::Find | Intent::Cancel)
            && !parsed.query.is_empty()
        {
            Resolution::NewRequest
        } else {
            Resolution::Unclear
        };
    }

    // Several matched. One last discriminator, because this case is common
    // with real filenames rather than exotic.
    //
    // "Resume(2)" matches both `Resume (2).pdf` and
    // `JV_s_Resume_Template (2).pdf` -- every answer word appears in both. But
    // it *is* the beginning of the first name and sits in the middle of the
    // second, and someone typing a name types it from the start. So a candidate
    // the answer aligns with from its first token wins, and only when exactly
    // one does.
    let aligned: Vec<usize> = hits
        .iter()
        .copied()
        .filter(|i| {
            let hay = name_tokens(*i);
            hay.len() >= meaningful.len()
                && meaningful
                    .iter()
                    .zip(hay.iter())
                    .all(|(t, h)| token_hits(t, h))
        })
        .collect();

    // Genuinely undecidable. Asking again beats picking the first.
    only(&aligned).map_or(Resolution::Unclear, Resolution::Picked)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pending(names: &[&str]) -> Pending {
        pending_in(&names.iter().map(|n| (*n, "Downloads")).collect::<Vec<_>>())
    }

    /// Candidates with explicit folders, for the duplicate-name cases.
    fn pending_in(entries: &[(&str, &str)]) -> Pending {
        Pending {
            candidates: entries
                .iter()
                .enumerate()
                .map(|(i, (n, f))| Candidate {
                    file_id: format!("f_{i}"),
                    name: n.to_string(),
                    folder: f.to_string(),
                })
                .collect(),
            intent: Intent::Fetch,
            asked_at: Instant::now(),
            selected: None,
        }
    }

    /// What the real machine looks like after DigiPet has delivered anything:
    /// the same three names in two folders, plus the near-misses that made the
    /// old contains-all-tokens pass useless.
    fn real_machine() -> Pending {
        pending_in(&[
            ("Resume.pdf", "Downloads"),
            ("Resume.pdf", "Desktop"),
            ("Resume (2).pdf", "Downloads"),
            ("Resume (2).pdf", "Desktop"),
            ("JV_s_Resume_Template.pdf", "Downloads"),
            ("JV_s_Resume_Template (2).pdf", "Downloads"),
            ("Thrilok's Resume.pdf", "things"),
            ("Thriloknath resume.pdf", "Downloads"),
        ])
    }

    /// The four resumes from the reported bug.
    fn resumes() -> Pending {
        pending(&[
            "Resume.pdf",
            "Resume (2).pdf",
            "Resume_2026.pdf",
            "Resume_Final.pdf",
        ])
    }

    #[test]
    fn the_exact_reported_answer_picks_the_second_file() {
        // "get my resume" -> question -> "Resume(2)". This is the bug.
        assert_eq!(resolve("Resume(2)", &resumes()), Resolution::Picked(1));
    }

    /// The same answer against a real machine's candidate list, where another
    /// file also ends in "(2)". Both contain every answer word; only one of
    /// them *starts* with it.
    #[test]
    fn a_name_typed_from_the_start_beats_one_that_merely_contains_it() {
        let p = pending(&[
            "JV_s_Resume_Template (1).pdf",
            "JV_s_Resume_Template (2).pdf",
            "Resume (2).pdf",
            "Resume.pdf",
            "Thrilok's Resume (1).pdf",
        ]);
        assert_eq!(resolve("Resume(2)", &p), Resolution::Picked(2));
    }

    /// The tie-break only fires when it is decisive. Two names that both start
    /// the same way stay unresolved.
    #[test]
    fn two_equally_aligned_candidates_stay_unclear() {
        let p = pending(&["Report_A.pdf", "Report_B.pdf"]);
        assert_eq!(resolve("report", &p), Resolution::Unclear);
    }

    #[test]
    fn a_full_filename_picks_its_file() {
        assert_eq!(
            resolve("Resume_2026.pdf", &resumes()),
            Resolution::Picked(2)
        );
    }

    #[test]
    fn a_position_picks_by_position() {
        assert_eq!(resolve("the second one", &resumes()), Resolution::Picked(1));
        assert_eq!(resolve("2", &resumes()), Resolution::Picked(1));
        assert_eq!(resolve("first", &resumes()), Resolution::Picked(0));
        assert_eq!(resolve("the last one", &resumes()), Resolution::Picked(3));
    }

    #[test]
    fn a_distinguishing_word_is_enough() {
        assert_eq!(resolve("the 2026 one", &resumes()), Resolution::Picked(2));
        assert_eq!(resolve("final", &resumes()), Resolution::Picked(3));
    }

    /// The safety property: an answer that identifies nothing delivers nothing.
    #[test]
    fn an_answer_that_identifies_nothing_stays_unclear() {
        for answer in [
            "that one",       // no identifying content at all
            "yes please",     // agreement, not a choice
            "the purple one", // a word matching no candidate
            "umm",
        ] {
            assert_eq!(
                resolve(answer, &resumes()),
                Resolution::Unclear,
                "{answer:?} must not resolve to a file"
            );
        }
    }

    #[test]
    fn an_answer_matching_several_candidates_stays_unclear() {
        // "resume" is the stem of both and the whole name of neither. Picking
        // the first would be a guess.
        let p = pending(&["Resume_A.pdf", "Resume_B.pdf"]);
        assert_eq!(resolve("resume", &p), Resolution::Unclear);
    }

    /// The same word against a list where one candidate *is* called exactly
    /// that. P2 makes it an answer rather than an ambiguity -- "Resume" names
    /// `Resume.pdf` and nothing else, however many other files start the same
    /// way. This test used to assert `Unclear`, which was the old resolver's
    /// behaviour and not a property worth keeping.
    #[test]
    fn a_stem_that_names_exactly_one_candidate_is_an_answer() {
        assert_eq!(resolve("resume", &resumes()), Resolution::Picked(0));
    }

    #[test]
    fn a_position_past_the_end_is_not_a_wrap_around() {
        assert_eq!(
            resolve("the fourth one", &pending(&["a.pdf"])),
            Resolution::Unclear
        );
    }

    /// Changing your mind mid-question must work.
    #[test]
    fn a_fresh_command_is_not_an_answer() {
        assert_eq!(
            resolve("get my portfolio", &resumes()),
            Resolution::NewRequest
        );
        assert_eq!(resolve("find my taxes", &resumes()), Resolution::NewRequest);
    }

    /// A name answer wins over the command reading, so a candidate whose own
    /// name begins with a verb is still selectable.
    #[test]
    fn a_candidate_named_like_a_command_is_still_answerable() {
        let p = pending(&["Open House.pdf", "Closing Notes.pdf"]);
        assert_eq!(resolve("open house", &p), Resolution::Picked(0));
    }

    // ---------------------------------------------------------- priority tiers

    /// P1. The case the whole task exists for: typing what is on the screen.
    #[test]
    fn an_exact_filename_picks_its_file() {
        assert_eq!(resolve("Resume.pdf", &resumes()), Resolution::Picked(0));
        assert_eq!(resolve("Resume (2).pdf", &resumes()), Resolution::Picked(1));
        // Case and punctuation are the user's business, not ours.
        assert_eq!(resolve("resume.PDF", &resumes()), Resolution::Picked(0));
    }

    /// P1 must beat the looser tiers. "Resume.pdf" contains {resume, pdf},
    /// which every candidate here also contains -- the old resolver got as far
    /// as a tie-break and this one does not need to.
    #[test]
    fn an_exact_name_wins_over_candidates_that_merely_contain_it() {
        let p = pending(&["Resume.pdf", "Resume (2).pdf", "My Resume Draft.pdf"]);
        assert_eq!(resolve("Resume.pdf", &p), Resolution::Picked(0));
    }

    /// P2. The extension is not the identifying part.
    #[test]
    fn a_filename_without_its_extension_picks_its_file() {
        assert_eq!(resolve("Resume", &resumes()), Resolution::Picked(0));
        assert_eq!(resolve("Resume_2026", &resumes()), Resolution::Picked(2));
    }

    /// P3. Bare integers, past the five the old table stopped at.
    #[test]
    fn a_bare_number_picks_by_position() {
        let p = pending(&[
            "a.pdf", "b.pdf", "c.pdf", "d.pdf", "e.pdf", "f.pdf", "g.pdf",
        ]);
        assert_eq!(resolve("1", &p), Resolution::Picked(0));
        assert_eq!(resolve("2", &p), Resolution::Picked(1));
        assert_eq!(resolve("7", &p), Resolution::Picked(6));
        assert_eq!(resolve("seventh", &p), Resolution::Picked(6));
        // Zero is not a position in a list people read as 1-based.
        assert_eq!(resolve("0", &p), Resolution::Unclear);
        assert_eq!(resolve("8", &p), Resolution::Unclear);
    }

    // ------------------------------------------------------ duplicate names

    /// The reported failure, reproduced. Two files really are called
    /// `Resume.pdf`, so the exact name is not an answer.
    #[test]
    fn a_duplicated_filename_stays_ambiguous() {
        assert_eq!(resolve("Resume.pdf", &real_machine()), Resolution::Unclear);
        assert_eq!(
            resolve("Resume (2).pdf", &real_machine()),
            Resolution::Unclear
        );
    }

    /// And the way out of it. The folder is the only thing that differs, so it
    /// is what the user has to be able to say.
    #[test]
    fn a_folder_resolves_a_duplicated_filename() {
        let p = real_machine();
        assert_eq!(
            resolve("Resume.pdf in Downloads", &p),
            Resolution::Picked(0)
        );
        assert_eq!(resolve("Resume.pdf Desktop", &p), Resolution::Picked(1));
        assert_eq!(
            resolve("Resume (2).pdf from Desktop", &p),
            Resolution::Picked(3)
        );
    }

    /// A folder alone answers when it leaves exactly one candidate.
    #[test]
    fn a_folder_alone_answers_when_it_is_decisive() {
        let p = pending_in(&[("Resume.pdf", "Downloads"), ("Resume.pdf", "Desktop")]);
        assert_eq!(resolve("the one in Desktop", &p), Resolution::Picked(1));
        // But not when several candidates share that folder.
        assert_eq!(
            resolve("the one in Downloads", &real_machine()),
            Resolution::Unclear
        );
    }

    /// The real machine still resolves an unambiguous name.
    #[test]
    fn a_unique_name_resolves_even_among_duplicates() {
        let p = real_machine();
        assert_eq!(
            resolve("JV_s_Resume_Template.pdf", &p),
            Resolution::Picked(4)
        );
        assert_eq!(resolve("Thriloknath resume.pdf", &p), Resolution::Picked(7));
    }

    #[test]
    fn a_question_goes_stale() {
        let mut p = resumes();
        assert!(!p.is_stale());
        p.asked_at = Instant::now() - PENDING_TTL - Duration::from_secs(1);
        assert!(p.is_stale());
    }
}

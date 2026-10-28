//! Making the user's words look more like a filename, locally.
//!
//! This is the whole semantic layer, and it is deliberately small. The
//! measurement that sized it: on the frozen semantic benchmark, lexical
//! retrieval scored 29/37, and the eight misses had **three different causes**,
//! only one of which was vocabulary.
//!
//! ```text
//! 3  the coverage floor rejecting a correct, sole, top-ranked candidate
//!    because the user added a describing word ("expenses spreadsheet")
//! 1  a genuine synonym gap ("curriculum vitae" appears in no filename)
//! 3  synonyms that would settle an ambiguity (deck/slides, talk/presentation)
//! 1  a clarification that is arguably already right
//! ```
//!
//! So the dominant cause was not "the index does not know that a CV is a
//! resume". It was that DigiPet indexes **filenames only** -- there is no
//! document text anywhere -- and a filename does not contain the words people
//! use to describe what a file *is*. Nobody names a file `Expenses
//! Spreadsheet.csv`; they name it `Expenses.csv` and then ask for "the
//! expenses spreadsheet".
//!
//! That is why there are no embeddings here. Embeddings model meaning in text,
//! and the only text is a two-word filename; the gap being closed is one of
//! vocabulary, not of meaning, and a vocabulary gap is a table.
//!
//! # Where this sits
//!
//! Before retrieval, never inside it:
//!
//! ```text
//! request -> understanding -> concept::normalize -> search -> rank -> guard
//! ```
//!
//! Ranking, the coverage floor, the ambiguity margin and the recency rule are
//! all untouched. This only changes the words handed to them, which keeps the
//! safety properties exactly where they were measured.
//!
//! # Why rewriting and not expanding
//!
//! Coverage is the fraction of *query* tokens a name accounts for, so adding
//! candidate synonyms to a query lowers coverage and pushes good matches under
//! the floor. Expansion actively fights the safety net. Rewriting to one
//! canonical token leaves coverage alone or improves it.

/// Words that describe a kind of file rather than name one.
///
/// Dropped before searching, because no filename contains them and every one
/// present drags coverage down: "expenses spreadsheet" covers `Expenses.csv`
/// at 1/2 = 0.5, under the 0.6 floor, so a correct and unrivalled match was
/// being refused.
///
/// Only words that are *never* part of a real filename in a way that matters
/// belong here. `report`, `notes` and `log` are excluded on purpose -- they
/// describe a kind of file and are also what files are actually called.
const DESCRIPTORS: &[&str] = &[
    "file",
    "files",
    "document",
    "documents",
    "doc",
    "spreadsheet",
    "recording",
    "details",
    "copy",
    "version",
    "thing",
    "stuff",
    "item",
];

/// Multi-word phrases that mean one filename token, longest first.
///
/// Checked before the single-word table so "curriculum vitae" is read whole
/// rather than as two unknown words.
const PHRASES: &[(&[&str], &str)] = &[
    (&["curriculum", "vitae"], "cv"),
    (&["curriculum", "vita"], "cv"),
    (&["slide", "deck"], "slides"),
];

/// Single words that mean the same thing as a word people actually use in
/// filenames. Left-hand side is what was said; right-hand side is what to
/// search for.
///
/// Kept to pairs that are genuinely interchangeable in a filename. A loose
/// entry here does real damage: it silently searches for something other than
/// what was asked, which is the exact failure the constraint guard exists to
/// prevent one layer up.
const ALIASES: &[(&str, &str)] = &[
    ("resume", "resume"),
    ("cv", "cv"),
    ("photo", "photo"),
    ("picture", "photo"),
    ("pic", "photo"),
    ("bill", "invoice"),
    ("receipt", "invoice"),
];

/// Words that name the same kind of thing on disk.
///
/// Equivalence rather than rewriting, because the relation is **mutual** and a
/// one-way rewrite cannot express that. "workshop deck" wants
/// `Workshop_Slides.pptx` and "training slides" wants `Training_Deck.pptx`;
/// normalising either direction satisfies one case and breaks the other.
///
/// Deliberately tiny. Every entry is a licence to return a file whose name
/// does not contain the word the user said, so the bar is that the two words
/// are genuinely interchangeable *as filenames*. `thesis`/`dissertation` and
/// `invoice`/`statement` are absent for that reason: people use them to mean
/// different documents, and guessing wrong here is a wrong delivery.
const EQUIVALENT: &[&[&str]] = &[
    &["cv", "resume"],
    &["slides", "deck", "presentation", "talk"],
];

/// Do these two words name the same kind of file?
///
/// Compared as whole tokens, unlike the literal path which matches on prefix.
/// A prefix rule here would let `deck` reach `decoration`, and a synonym that
/// fires by accident is worse than one that never fires.
pub fn equivalent(query_token: &str, name_token: &str) -> bool {
    if query_token == name_token {
        return true;
    }
    EQUIVALENT
        .iter()
        .any(|class| class.contains(&query_token) && class.contains(&name_token))
}

/// Every word that could satisfy this query token, itself included.
///
/// Widens **recall** only. Scoring is untouched: a file reached through an
/// equivalent still lands in the token-coverage tier and still tops out below
/// a prefix match, so a wider net cannot promote anything past a literal name.
///
/// Without this, equivalence can only re-rank what FTS already returned -- and
/// FTS matches the literal token, so a query of "cv" never retrieves a file
/// called `Resume.pdf` at all.
///
/// **This was removed once and put back, and the reason is worth keeping.**
/// The frozen benchmark scores slightly *better* without it (37 cases: 36 vs
/// 35; the 110-case benchmark: 70 correct files vs 68), so it looked like
/// dead weight. On the real filesystem it is the whole feature:
///
/// ```text
/// "Find my CV."           without: CVR PAYMENT.pdf, a keysmash, a .dll
///                         with:    every Resume.pdf the user owns
/// "Get my presentation."  without: delivered Presentation.bmp, confidently
///                         with:    asked between the bitmaps and the real PDF
/// ```
///
/// The benchmark corpus holds both `CV.pdf` and `Resume.pdf`, so "cv" finds an
/// exact match there and the synonym never has to work. The user's disk holds
/// resumes and no CV, which is exactly when it does. A frozen corpus can only
/// measure the situations somebody thought to put in it.
pub fn expansions(token: &str) -> Vec<&'static str> {
    EQUIVALENT
        .iter()
        .find(|class| class.contains(&token))
        .map(|class| class.to_vec())
        .unwrap_or_default()
}

/// Rewrite a query into the words a filename is likely to use.
///
/// Returns the query unchanged when nothing applies, which is the common case
/// and must stay cheap.
pub fn normalize(query: &str) -> String {
    let words: Vec<String> = query
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect();
    if words.is_empty() {
        return query.to_string();
    }

    // Phrases first, so their parts are not translated individually.
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        let mut matched = false;
        for (phrase, to) in PHRASES {
            if words[i..].starts_with(
                &phrase
                    .iter()
                    .map(|p| p.to_string())
                    .collect::<Vec<_>>()[..],
            ) {
                out.push((*to).to_string());
                i += phrase.len();
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }

        let w = &words[i];
        if DESCRIPTORS.contains(&w.as_str()) {
            i += 1;
            continue;
        }
        let canonical = ALIASES
            .iter()
            .find(|(from, _)| from == w)
            .map(|(_, to)| (*to).to_string())
            .unwrap_or_else(|| w.clone());
        out.push(canonical);
        i += 1;
    }

    // Never hand back nothing. A query of pure describing words -- "get me the
    // document" -- would otherwise become an empty search, which the router
    // reads as "filters only" and answers with the whole index. Leaving it
    // untouched lets it fail the way it always did: finding nothing.
    if out.is_empty() {
        return query.to_string();
    }
    out.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describing_words_are_dropped() {
        assert_eq!(normalize("expenses spreadsheet"), "expenses");
        assert_eq!(normalize("insurance details"), "insurance");
        assert_eq!(normalize("podcast recording"), "podcast");
        assert_eq!(normalize("the file with my warranty"), "the with my warranty");
    }

    #[test]
    fn phrases_resolve_before_their_parts() {
        assert_eq!(normalize("curriculum vitae"), "cv");
        assert_eq!(normalize("my curriculum vitae"), "my cv");
        assert_eq!(normalize("slide deck"), "slides");
    }

    #[test]
    fn ordinary_queries_are_untouched() {
        for q in [
            "resume",
            "project report",
            "machine learning notes",
            "q3 forecast",
            "bibliography",
        ] {
            assert_eq!(normalize(q), q, "{q} must pass through unchanged");
        }
    }

    /// A query of nothing but describing words must not become an empty
    /// search. Empty means "filters only" downstream, which would offer the
    /// entire index as candidates.
    #[test]
    fn an_all_descriptor_query_is_left_alone() {
        assert_eq!(normalize("document"), "document");
        assert_eq!(normalize("the file"), "the");
        assert_eq!(normalize("files"), "files");
    }

    #[test]
    fn equivalence_is_mutual() {
        // The property a one-way rewrite could not express, and the whole
        // reason this mechanism exists.
        assert!(equivalent("deck", "slides"));
        assert!(equivalent("slides", "deck"));
        assert!(equivalent("presentation", "talk"));
        assert!(equivalent("talk", "presentation"));
        assert!(equivalent("cv", "resume"));
        assert!(equivalent("resume", "cv"));
    }

    /// Unrelated words must not become equivalent, and equivalence must not
    /// spread by prefix. A synonym that fires by accident returns a file the
    /// user never named.
    #[test]
    fn unrelated_words_are_never_equivalent() {
        for (a, b) in [
            ("deck", "decoration"),
            ("deck", "docket"),
            ("cv", "cvr"),
            ("resume", "resumption"),
            ("talk", "talkative"),
            ("slides", "slider"),
            ("thesis", "dissertation"),
            ("invoice", "statement"),
            ("report", "presentation"),
            ("budget", "forecast"),
        ] {
            assert!(!equivalent(a, b), "{a} must not be equivalent to {b}");
            assert!(!equivalent(b, a), "{b} must not be equivalent to {a}");
        }
    }

    /// Equivalence classes must stay small enough to enumerate and defend.
    /// A dictionary that grows past this is one nobody is auditing.
    #[test]
    fn the_equivalence_table_stays_small() {
        let total: usize = EQUIVALENT.iter().map(|c| c.len()).sum();
        assert!(
            EQUIVALENT.len() <= 6 && total <= 24,
            "{} classes / {total} words -- if this is growing, the approach needs \
             rethinking rather than more rows",
            EQUIVALENT.len()
        );
    }

    #[test]
    fn aliases_are_conservative() {
        // Interchangeable in a filename.
        assert_eq!(normalize("picture"), "photo");
        assert_eq!(normalize("receipt"), "invoice");
        // Not interchangeable, and must stay separate: a thesis is not a
        // dissertation on disk unless the file says so.
        assert_eq!(normalize("dissertation"), "dissertation");
        assert_eq!(normalize("thesis"), "thesis");
    }
}

//! Turning a rough transcript into an intent and a query.
//!
//! This layer exists because of a measurement. Speech recognition on a real
//! microphone produced transcripts like:
//!
//! ```text
//!   "I don't know, fetch my files. Yeah."
//! ```
//!
//! which is a poor transcript containing a perfectly clear command. The old
//! parser lost it, and not because of anything Whisper did. It worked
//! **subtractively**: strip the words it recognised -- verbs, filler -- and
//! treat whatever survived as the search query. Applied to the above that
//! leaves `don t know files yeah`, so the one correct word is buried in the
//! four wrong ones and the search finds nothing.
//!
//! Subtractive parsing has the failure mode backwards. It assumes everything
//! unrecognised is signal, when in a transcript from a noisy room most of it
//! is noise. So this layer is **anchored** instead: find the command verb, and
//! read the subject from the span that follows it. Anything before the verb is
//! preamble by construction -- greetings, false starts, whatever the model
//! invented from room tone -- and needs no list of known-bad words to discard.
//!
//! The distinction matters for what happens to *unknown* words. Subtractive
//! parsing keeps them, so a hallucination becomes a search term. Anchored
//! parsing keeps only what sits where a subject belongs, so an unrecognised
//! filename still works -- "fetch my Caraxes drawings" needs no vocabulary
//! entry for "Caraxes" -- while an unrecognised interjection three words
//! earlier is ignored for free.

/// What the speaker wants done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intent {
    /// Deliver it: the cat walks over and brings the file.
    Fetch,
    /// Just say where it is.
    Find,
    /// Stop what is running.
    Cancel,
    /// Nothing recognisable. Not an error -- most speech is not a command.
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Command {
    pub intent: Intent,
    /// Normalised search terms, space-joined. Empty when the transcript names
    /// no subject.
    pub query: String,
    /// A file extension the speaker named explicitly ("my resume pdf").
    pub extension: Option<String>,
    /// A destination this system cannot deliver to, if one was named.
    pub refused_destination: Option<String>,
}

/// Verbs that mean "bring it to me".
const FETCH_VERBS: &[&str] = &[
    "fetch", "bring", "grab", "get", "carry", "deliver", "retrieve", "open", "pass", "hand",
];

/// Verbs that mean "just tell me where it is".
///
/// `list` is deliberately absent, and the benchmark is why. It collides with a
/// very common noun: "shopping list", "reading list", "price list", "todo
/// list". Because extraction anchors on the *last* verb, "fetch my shopping
/// list" anchored on `list`, leaving nothing after it -- so a perfectly
/// ordinary request produced intent Find and an empty query, and the cat asked
/// which file the user meant.
///
/// As a command verb it was redundant anyway: "find", "search" and "show" all
/// cover it. The noun is worth far more than the verb.
const FIND_VERBS: &[&str] = &["find", "search", "locate", "where", "show"];

const CANCEL_VERBS: &[&str] = &["cancel", "stop", "abort", "nevermind"];

/// Words that carry no search signal wherever they appear.
///
/// Only closed-class words -- articles, pronouns, politeness. Deliberately no
/// nouns: a noun in the subject position is the thing being asked for, even an
/// unusual one, and a vocabulary list that decides which nouns are "real" would
/// break exactly the filenames this product exists to find.
const FILLER: &[&str] = &[
    "a", "an", "the", "my", "me", "mine", "your", "our", "i", "you", "it", "its", "that", "this",
    "these", "those", "some", "any", "of", "for", "and", "then", "just", "up", "over", "here",
    "there", "please", "kindly", "quickly", "now", "back", "again", "one", "thing", "stuff",
];

/// Conversational scaffolding that only ever appears at an edge.
///
/// Trailing acknowledgements especially: recognisers append "yeah", "right",
/// "okay" when a speaker's voice trails off, and none of them is ever part of
/// a filename.
const PLEASANTRY: &[&str] = &[
    "hello",
    "hi",
    "hiya",
    "hey",
    "yo",
    "greetings",
    "yeah",
    "yep",
    "yes",
    "no",
    "ok",
    "okay",
    "right",
    "thanks",
    "thank",
    "cheers",
    "sorry",
    "um",
    "uh",
    "erm",
    "well",
    "so",
    "cat",
    "kitty",
    "dog",
    "computer",
];

/// Words that introduce a destination rather than a subject.
const DESTINATION_LEAD: &[&str] = &["to", "onto", "into", "in", "on", "at", "from"];

/// Destinations this system cannot deliver to, so it can decline clearly.
const UNSUPPORTED_DESTINATIONS: &[&str] = &[
    "documents",
    "downloads",
    "folder",
    "email",
    "mail",
    "onedrive",
    "cloud",
    "printer",
    "usb",
    "drive",
    "trash",
    "recycle",
    "phone",
];

/// Destinations that are simply the desktop, and so are not part of a query.
const DESKTOP_WORDS: &[&str] = &["desktop", "screen"];

const KNOWN_EXTENSIONS: &[&str] = &[
    "pdf", "docx", "doc", "xlsx", "xls", "pptx", "ppt", "txt", "md", "csv", "png", "jpg", "jpeg",
    "zip", "mp3", "mp4",
];

/// Does this text name the desktop -- the one destination DigiPet can use?
///
/// Used to read "okay, put it on the desktop" as an instruction about a file
/// already chosen rather than as a request with no subject. `put` is not a
/// command verb here and never will be: it means move, and DigiPet copies.
pub fn names_desktop(text: &str) -> bool {
    words_of(text)
        .iter()
        .any(|w| DESKTOP_WORDS.contains(&w.as_str()))
}

/// Words that stand in for a file already under discussion, carrying no
/// identity of their own. "get it" names no file; "get my invoice" does.
const REFERENCE_WORDS: &[&str] = &["it", "that", "this", "them", "those", "one", "ones"];

/// Is this query nothing but a reference to something already chosen?
pub fn is_reference_query(query: &str) -> bool {
    let w = words_of(query);
    !w.is_empty() && w.iter().all(|t| REFERENCE_WORDS.contains(&t.as_str()))
}

/// Split into lowercase alphanumeric words.
///
/// Contractions fragment here -- "don't" becomes "don" and "t" -- which is
/// harmless precisely because the anchored search never looks before the verb.
fn words_of(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

fn classify(word: &str) -> Option<Intent> {
    if CANCEL_VERBS.contains(&word) {
        Some(Intent::Cancel)
    } else if FETCH_VERBS.contains(&word) {
        Some(Intent::Fetch)
    } else if FIND_VERBS.contains(&word) {
        Some(Intent::Find)
    } else {
        None
    }
}

/// Read one transcript.
pub fn parse(transcript: &str) -> Command {
    let words = words_of(transcript);

    // The anchor is the FIRST command verb, not the last.
    //
    // Last-verb anchoring was chosen to survive a hallucinated lead-in that
    // might carry a spurious early verb. It cost more than it saved. English
    // puts the verb before its object, so the last verb-like word in "fetch my
    // shopping list" or "get my slide show" is a noun -- and anchoring there
    // ate the subject, leaving an empty query and a request that could never
    // work. Dropping `list` from the verb list papered over one instance;
    // `show` had it too, and so would the next word added.
    //
    // The lead-in worry did not materialise. Across every transcript observed
    // from a real microphone the invented preamble contained no command verb,
    // and the corpus keeps that honest: "And I will fetch my files." and
    // "I don't know, fetch my files. Yeah." are both in it.
    let anchor = words
        .iter()
        .enumerate()
        .find_map(|(i, w)| classify(w).map(|intent| (i, intent)));

    let (verb_at, intent) = match anchor {
        Some((i, intent)) => (Some(i), intent),
        None => (None, Intent::Unknown),
    };

    if intent == Intent::Cancel {
        return Command {
            intent,
            query: String::new(),
            extension: None,
            refused_destination: None,
        };
    }

    // No verb, no command. Falling back to scanning the whole transcript was
    // tempting -- a lost verb still leaves a findable noun -- but it reinstates
    // subtractive parsing through the back door, and the corpus caught it:
    // "all of that's my favorite" became the query `all s favorite`, and "that's
    // kind of funny" became `s kind funny`. Both are idle remarks, and both
    // would have started a search.
    //
    // The cost is real and smaller: "Hello, that my files right now right",
    // where the recogniser lost "fetch", now reports Unknown rather than
    // guessing Fetch. The agent asks instead of acting, which is the right
    // answer to a sentence nobody can confidently read as an instruction.
    let refused_destination = unsupported_destination(&words);

    let Some(verb_index) = verb_at else {
        return Command {
            intent: Intent::Unknown,
            query: String::new(),
            extension: None,
            // Carried even with no verb. "email my resume to my documents"
            // names an action this system does not have, so no anchor is
            // found -- but the destination is unmistakable, and naming what
            // cannot be done is more use than asking the speaker to rephrase.
            refused_destination,
        };
    };
    let tail: &[String] = &words[verb_index + 1..];
    let extension = tail
        .iter()
        .find(|w| KNOWN_EXTENSIONS.contains(&w.as_str()))
        .cloned();

    // Stop at a destination phrase: "fetch my resume to my desktop" asks for
    // the resume, not for a desktop.
    let subject_end = tail
        .iter()
        .position(|w| DESTINATION_LEAD.contains(&w.as_str()))
        .unwrap_or(tail.len());

    // Verb-like words are kept here on purpose. Past the anchor they are
    // nouns: the "show" in "slide show", the "list" in "shopping list", the
    // "open" in "open house". Stripping them is what turned a named subject
    // into an empty query.
    let mut subject: Vec<&str> = tail[..subject_end]
        .iter()
        .map(|w| w.as_str())
        .filter(|w| !FILLER.contains(w) && !DESKTOP_WORDS.contains(w))
        .collect();

    // Pleasantries only count as noise at the edges. In the middle they are
    // more likely to be part of a name -- a file really can be called
    // "yes minister notes" -- and the anchored span is short enough that a
    // middle word is almost certainly the subject.
    while subject.first().is_some_and(|w| PLEASANTRY.contains(w)) {
        subject.remove(0);
    }
    while subject.last().is_some_and(|w| PLEASANTRY.contains(w)) {
        subject.pop();
    }

    // An extension named out loud is a filter, not a search term, unless it is
    // all the speaker gave us.
    if let Some(ext) = &extension {
        if subject.len() > 1 {
            subject.retain(|w| w != ext);
        }
    }

    Command {
        intent,
        query: subject.join(" "),
        extension,
        refused_destination,
    }
}

/// A destination the speaker named that this system will not deliver to.
fn unsupported_destination(words: &[String]) -> Option<String> {
    let lead = words
        .iter()
        .position(|w| DESTINATION_LEAD.contains(&w.as_str()))?;
    // "from downloads" describes where a file lives, not where to put it, and
    // refusing it would decline a perfectly ordinary request.
    if words[lead] == "from" {
        return None;
    }
    words[lead..]
        .iter()
        .find(|w| UNSUPPORTED_DESTINATIONS.contains(&w.as_str()))
        .map(|w| format!("your {w}"))
}

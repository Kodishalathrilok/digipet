//! Turning a time the user said into a time the index understands.
//!
//! The model is not asked for epoch seconds any more, and the measurements are
//! why. Across the eleven temporal cases it emitted a bound five times and got
//! the arithmetic wrong on four of them: "two days ago" and "a few days ago"
//! both landed *in the future*, and "this week" and "last week" both resolved
//! to roughly `now`, which excludes every file that exists. One case out of
//! five was right.
//!
//! That is a predictable way to fail. A language model is reading a sentence,
//! not consulting a clock, and 1788630953 is not a thing anyone can sanity
//! check by looking at it. So the split is now:
//!
//! ```text
//! model  ->  "two days ago"        (what the user said)
//! Rust   ->  after / before        (what the clock says)
//! ```
//!
//! The other six failures were a different problem entirely, and worth naming
//! because it is not a model weakness: **"latest" is not a range.**
//! `modified_after`/`modified_before` describe a window, and a superlative
//! describes an ordering. Asked for "my latest resume" the model emitted no
//! bound at all -- correctly, since there is no window that means "the newest
//! one". That gap belongs to the schema, and `Resolved::Newest` closes it.

/// What a time expression turns into once a clock is applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Resolved {
    /// A window. Either end may be open.
    Window {
        after: Option<i64>,
        before: Option<i64>,
    },
    /// "the newest one" -- an ordering over the matches, not a filter on them.
    Newest,
}

const DAY: i64 = 86_400;

/// Midnight at the start of the day containing `t`, in UTC.
///
/// UTC rather than local time, deliberately and with a known cost: `now_secs`
/// and every `modified_at` in the index are UTC epoch seconds, so a day
/// boundary computed here lines up with the data. It will be off by the
/// machine's offset for someone asking "today" near midnight, which is a
/// smaller and more predictable error than the timezone-conversion bugs the
/// alternative invites. A real fix needs a timezone crate, and that is a
/// dependency this has not yet earned.
///
/// ponytail: UTC day boundaries, no tz database. Revisit if a user outside UTC
/// reports "today" behaving oddly near midnight.
fn start_of_day(t: i64) -> i64 {
    t - t.rem_euclid(DAY)
}

/// Small English numbers, so "two days ago" does not need a parser.
fn word_number(w: &str) -> Option<i64> {
    Some(match w {
        "a" | "an" | "one" => 1,
        "two" | "couple" => 2,
        "three" | "few" => 3,
        "four" => 4,
        "five" => 5,
        "six" => 6,
        "seven" => 7,
        "ten" => 10,
        _ => w.parse::<i64>().ok()?,
    })
}

/// Read a time expression against a clock.
///
/// Returns `None` for anything not recognised, and that is the safe answer:
/// an unresolved expression leaves the action carrying no bound, the
/// constraint guard sees a temporal request with nothing to show for it, and
/// the user gets a question. Guessing a window would be the one outcome worse
/// than asking.
pub fn resolve(expr: &str, now: i64) -> Option<Resolved> {
    let words: Vec<String> = expr
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect();
    if words.is_empty() {
        return None;
    }
    let joined = words.join(" ");
    let today = start_of_day(now);

    // Superlatives first: they look temporal and are not windows.
    if joined.contains("latest")
        || joined.contains("newest")
        || joined.contains("most recent")
        || joined.contains("last modified")
    {
        return Some(Resolved::Newest);
    }

    // "N days ago", "a few days ago", "two weeks ago".
    if let Some(ago) = words.iter().position(|w| w == "ago") {
        let unit = words.get(ago.wrapping_sub(1))?;
        let n = ago
            .checked_sub(2)
            .and_then(|i| words.get(i))
            .and_then(|w| word_number(w))
            .unwrap_or(1);
        let span = match unit.as_str() {
            "day" | "days" => DAY,
            "week" | "weeks" => 7 * DAY,
            "month" | "months" => 30 * DAY,
            "hour" | "hours" => 3_600,
            "minute" | "minutes" => 60,
            _ => return None,
        };
        // A whole day named in the past is that day, not everything since it.
        // "the shopping list from two days ago" is not asking for yesterday's.
        if span == DAY {
            let start = today - n * DAY;
            return Some(Resolved::Window {
                after: Some(start),
                before: Some(start + DAY),
            });
        }
        return Some(Resolved::Window {
            after: Some(now - n * span),
            before: None,
        });
    }

    let window = |after: i64, before: Option<i64>| {
        Some(Resolved::Window {
            after: Some(after),
            before,
        })
    };

    match joined.as_str() {
        "today" => window(today, None),
        "yesterday" => window(today - DAY, Some(today)),
        "tonight" | "this evening" => window(today + 18 * 3_600, None),
        "this morning" | "before lunch" | "before noon" => {
            window(today, Some(today + 12 * 3_600))
        }
        "this afternoon" | "after lunch" => window(today + 12 * 3_600, Some(today + 18 * 3_600)),
        "last night" => window(today - DAY + 18 * 3_600, Some(today)),
        "this week" | "recently" | "just now" | "recent" => window(now - 7 * DAY, None),
        // The week just gone, read generously. "last week" said on a Monday
        // reaches back further than seven days, and a window that is slightly
        // too wide costs a clarification while one that is too narrow silently
        // excludes the file being asked for.
        "last week" => window(now - 14 * DAY, None),
        "this month" | "last month" => window(now - 31 * DAY, None),
        "this year" | "last year" => window(now - 365 * DAY, None),
        _ => {
            // "around 3 pm", "at 5pm" -- a clock time today, give or take.
            if let Some(hour) = clock_hour(&words) {
                let at = today + hour * 3_600;
                return Some(Resolved::Window {
                    after: Some(at - 3_600),
                    before: Some(at + 3_600),
                });
            }
            None
        }
    }
}

/// A 24-hour hour-of-day from "3 pm", "3pm", "15".
fn clock_hour(words: &[String]) -> Option<i64> {
    for (i, w) in words.iter().enumerate() {
        // The bare word first. `"pm".strip_suffix("pm")` is `Some("")`, not
        // `None`, so testing the attached form first swallows "3 pm" and then
        // fails to parse an empty number.
        let (num, pm) = if w == "pm" || w == "am" {
            (words.get(i.wrapping_sub(1))?.clone(), w == "pm")
        } else if let Some(stripped) = w.strip_suffix("pm").filter(|s| !s.is_empty()) {
            (stripped.to_string(), true)
        } else if let Some(stripped) = w.strip_suffix("am").filter(|s| !s.is_empty()) {
            (stripped.to_string(), false)
        } else {
            continue;
        };
        let h: i64 = num.parse().ok()?;
        if !(1..=12).contains(&h) {
            return None;
        }
        return Some(match (h, pm) {
            (12, false) => 0,
            (12, true) => 12,
            (h, true) => h + 12,
            (h, false) => h,
        });
    }
    None
}

//! Deterministic metadata search over the local index.
//!
//! No LLM, no embeddings, no reranker. The future agent's job is to turn
//! "the PDF I was working on yesterday" into structured parameters; this
//! layer's job is to answer those parameters the same way every time.
//!
//! Determinism is a hard requirement, not a nicety: an agent that gets a
//! different top result for the same query cannot be reasoned about, and the
//! ambiguity signal below is what stops it silently guessing between two
//! near-equal candidates.
//!
//! Nothing here returns a filesystem path. Results carry `file_id`; resolving
//! that to a path is a trusted operation on the Rust side.

use rusqlite::{params_from_iter, types::Value, Connection};
use serde::{Deserialize, Serialize};

use super::models::{normalize_name, FileMeta};

/// How much of the request the best match must account for before the system
/// is willing to act on it without asking.
///
/// This exists because of a measured hole that the ambiguity margin cannot
/// close. A misheard command produced the transcript *"Get team students and
/// we'll see."*, and one file matched a single token of five -- `we` is a
/// prefix of `web` -- scoring 0.430 with no runner-up. The margin compares the
/// top two candidates, so with only one candidate it has nothing to say, and
/// the file was delivered confidently.
///
/// A score floor cannot separate those cases: across the 110-case benchmark the
/// weakest *correct* delivery scores 0.467 against this one's 0.430, which is
/// 0.037 of headroom and far too tight to rely on. Coverage separates them by
/// what they actually are -- one token of five matched versus all of them --
/// which is a gap of 0.8 rather than 0.037.
///
/// Set at three-fifths: **a majority of what the user said has to land**.
///
/// Raised from two-fifths, and the case that forced it is worth keeping. Asked
/// for "the error log from this week", the cloud brain correctly kept the time
/// bound, the filter then excluded `Error_Log.txt` for being a day outside the
/// window, and `Backup_Log.txt` was left alone in the results. One query token
/// of two matched -- `log` did, `error` did not -- for a coverage of 0.5, which
/// cleared a floor of 0.4. A single candidate is never "ambiguous", so nothing
/// else fired and the wrong file was delivered.
///
/// Two-fifths meant a two-word request could half-miss and still act. Three
/// puts the boundary where the sentence reads: more than half, or ask.
///
/// Measured cost on the 110-case retrieval benchmark: two deliveries become
/// clarifications (68 -> 66 correct-file), end-to-end success stays 100%, and
/// the wrong-delivery rate stays 0%.
pub const MIN_QUERY_COVERAGE: f64 = 0.6;

/// One candidate's score and how much of the request it explains.
struct Scored {
    value: f64,
    /// Fraction of query tokens this name accounts for, 0..=1.
    coverage: f64,
    reasons: Vec<String>,
}

/// Two candidates closer than this are reported as ambiguous.
///
/// 0.15 on a 0..1 scale: 0.95 vs 0.31 is a clear winner, 0.82 vs 0.80 is not.
/// Tuned to be forgiving -- asking the user "which one?" costs a second, and
/// delivering the wrong file costs their trust.
pub const AMBIGUITY_MARGIN: f64 = 0.15;

/// Prefix tier or better, after bonuses.
///
/// From the tier table in `score`: exact 1.00 / 0.95, prefix 0.80, token
/// coverage 0.35-0.70, bonus band +0.040. So 0.75 separates "the name really
/// matches" from "some of the words appear somewhere", with slack on both
/// sides.
///
/// This is what keeps "newest" honest. Asked for "my newest budget", recency
/// alone promotes `Project_Budget.xlsx` (64 days) over `Budget_2025.xlsx` (175
/// days) -- newer, but a different thing, and a wrong delivery. Recency orders
/// the strong name matches; it never promotes a weak one past a strong one.
const STRONG_NAME_MATCH: f64 = 0.75;

/// A day, for judging whether two files are equally "newest".
const ONE_DAY: i64 = 86_400;

/// How long recency keeps contributing. Beyond this a file is simply "old" and
/// contributes nothing, rather than sorting purely by date forever.
const RECENCY_WINDOW_DAYS: f64 = 180.0;

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SearchQuery {
    #[serde(default)]
    pub query: String,
    pub extension: Option<String>,
    pub modified_after: Option<i64>,
    pub modified_before: Option<i64>,
    /// Restrict to directories (true) or files (false).
    pub is_directory: Option<bool>,
    pub limit: Option<usize>,
    /// The request asked for the *newest* match rather than the best-named
    /// one. Off unless a superlative was resolved, so ordinary ranking is
    /// untouched.
    #[serde(default)]
    pub prefer_recent: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SearchHit {
    #[serde(flatten)]
    pub meta: FileMeta,
    pub score: f64,
    pub match_reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResults {
    pub results: Vec<SearchHit>,
    /// True when the top two candidates are too close to choose between.
    /// The agent must ask rather than pick.
    pub ambiguous: bool,
    /// The best match accounts for less of the request than
    /// [`MIN_QUERY_COVERAGE`]. Nothing here is worth acting on unasked.
    pub inconclusive: bool,
    pub total_considered: usize,
}

/// Split a user query into normalised tokens.
fn tokens(q: &str) -> Vec<String> {
    normalize_name(q)
        .split_whitespace()
        .filter(|t| !t.is_empty())
        .map(|t| t.to_string())
        .collect()
}

/// Build an FTS5 MATCH expression: every token as a prefix term, OR-joined.
///
/// Tokens come from `normalize_name`, so they are already alphanumeric-only --
/// which is also what makes this safe to interpolate. FTS5 has its own query
/// syntax and an unsanitised term would be an injection surface.
fn fts_expr(toks: &[String]) -> String {
    let mut terms: Vec<String> = Vec::new();
    for t in toks {
        terms.push(format!("\"{t}\"*"));
        for e in super::concept::expansions(t) { if e != t { terms.push(format!("\"{e}\"*")); } }
    }
    terms.join(" OR ")
}

struct Candidate {
    file_id: String,
    name: String,
    normalized_name: String,
    extension: Option<String>,
    size: Option<i64>,
    created_at: Option<i64>,
    modified_at: Option<i64>,
    is_directory: bool,
    project_id: Option<String>,
    parent_directory: String,
}

/// Score a candidate against the query. Returns (score, reasons).
///
/// The name match picks a tier; the bonuses only order candidates *within* it.
///
/// This used to work the other way round, and a benchmark showed what that
/// cost. Bonuses could total +0.22 against a tier gap of 0.20, and the final
/// score was clamped to 1.0 -- so an exact filename match earning roughly 1.18
/// was capped, while a merely-similar name a few days newer reached 0.99. The
/// two came out 0.007 apart, well inside the ambiguity margin, and "fetch
/// Resume.pdf" asked which resume was meant.
///
/// Two changes fix that together, and neither works alone. Bonuses are scaled
/// so their total cannot reach the smallest tier gap that matters, which keeps
/// an exact match strictly above a prefix match however stale it is. And with
/// bonuses bounded, the clamp is unnecessary -- scores now top out just above
/// 1.0, which nothing downstream cares about, because nothing treats a score
/// as a probability. Removing the clamp without bounding the bonuses would
/// have left a fresh prefix match able to tie a stale exact one.
///
/// The tiers, and what separates them:
///
/// ```text
///   exact name or stem     1.00  ┐ 0.16 worst-case gap, so an exact match
///   exact normalised       0.95  │ always clears the 0.15 margin against
///   prefix                 0.80  ┘ anything below prefix
///   token coverage    0.35-0.70
///   bonus band          +0.040   (extension, recency, project)
/// ```
fn score(c: &Candidate, toks: &[String], want_ext: Option<&str>, now: i64) -> Scored {
    let mut reasons = Vec::new();
    // How much of the request this name accounts for. The three name tiers all
    // match the query as a whole, so they cover it completely by construction;
    // only the coverage tier can be partial.
    let mut coverage = 1.0_f64;
    let name_lc = c.name.to_lowercase();
    let stem = name_lc
        .rsplit_once('.')
        .map(|(s, _)| s.to_string())
        .unwrap_or_else(|| name_lc.clone());
    let joined = toks.join(" ");

    // --- name signal (the dominant term) -------------------------------
    let mut base = 0.0;
    if !toks.is_empty() {
        if name_lc == joined || stem == joined {
            base = 1.0;
            reasons.push("exact_name_match".into());
        } else if c.normalized_name == joined {
            base = 0.95;
            reasons.push("exact_normalized_match".into());
        } else if c.normalized_name.starts_with(&joined) || stem.starts_with(&joined) {
            base = 0.8;
            reasons.push("prefix_match".into());
        } else {
            // Token coverage: how much of the query the name accounts for.
            let hay: Vec<&str> = c.normalized_name.split_whitespace().collect();
            // A query token counts when the name contains it literally, or
            // when the name uses an approved equivalent of it -- "deck" for
            // "slides". Equivalence is confined to this tier on purpose: the
            // tier tops out at 0.70 against a prefix match's 0.80, so no
            // synonym can ever outrank a literal filename match, whatever the
            // bonuses do.
            let mut hits = 0usize;
            let mut by_concept = false;
            for t in toks {
                if hay.iter().any(|h| h.starts_with(t.as_str())) {
                    hits += 1;
                } else if hay
                    .iter()
                    .any(|h| super::concept::equivalent(t, h))
                {
                    hits += 1;
                    by_concept = true;
                }
            }
            if hits > 0 {
                let frac = hits as f64 / toks.len() as f64;
                coverage = frac;
                base = 0.35 + 0.35 * frac;
                reasons.push(if hits == toks.len() {
                    "all_tokens_match".into()
                } else {
                    format!("partial_token_match_{hits}_of_{}", toks.len())
                });
                // Recorded so a delivery that leaned on a synonym is visible
                // in the match reasons rather than being indistinguishable
                // from a literal one.
                if by_concept {
                    reasons.push("semantic_equivalent".into());
                }
            }
        }
    } else {
        // No text query: filters alone decide, so everything starts level and
        // recency does the sorting.
        base = 0.5;
        reasons.push("filter_only".into());
    }

    if base == 0.0 {
        return Scored {
            value: 0.0,
            coverage,
            reasons,
        };
    }

    // --- bonuses -------------------------------------------------------
    //
    // These order candidates inside a tier. Their total is deliberately kept
    // below the 0.16 worst-case gap between the exact tier and the prefix
    // tier, so no amount of freshness lets a merely-similar name overtake an
    // exact one. Their relative weights are unchanged; only the scale is.
    let mut bonus = 0.0;
    if let Some(want) = want_ext {
        if c.extension.as_deref() == Some(want) {
            bonus += 0.020;
            reasons.push("extension_match".into());
        }
    } else if let Some(ext) = &c.extension {
        // The query naming the extension ("resume pdf") is a weak signal too.
        if toks.iter().any(|t| t == ext) {
            bonus += 0.010;
            reasons.push("extension_in_query".into());
        }
    }

    // --- recency -------------------------------------------------------
    if let Some(m) = c.modified_at {
        let age_days = ((now - m).max(0) as f64) / 86_400.0;
        if age_days < RECENCY_WINDOW_DAYS {
            let r = 0.015 * (1.0 - age_days / RECENCY_WINDOW_DAYS);
            bonus += r;
            if r > 0.0075 {
                reasons.push("recent".into());
            }
        }
    }

    // --- context -------------------------------------------------------
    if c.project_id.is_some() {
        bonus += 0.005;
        reasons.push("in_project".into());
    }
    // A directory is rarely what "fetch my resume" means. Left at full
    // strength on purpose: unlike the bonuses, this one *should* be able to
    // demote a candidate out of its tier.
    if c.is_directory {
        bonus -= 0.08;
        reasons.push("is_directory".into());
    }

    // No upper clamp. A score above 1.0 means an exact match that also earned
    // its bonuses, and flattening that away is what caused the defect this
    // function was rewritten to fix. The lower bound stays: a negative score
    // would invert the ordering.
    Scored {
        value: (base + bonus).max(0.0),
        coverage,
        reasons,
    }
}

pub fn search_files(conn: &Connection, q: &SearchQuery) -> rusqlite::Result<SearchResults> {
    let toks = tokens(&q.query);
    let limit = q.limit.unwrap_or(20).min(200);
    let want_ext = q
        .extension
        .as_ref()
        .map(|e| e.trim_start_matches('.').to_lowercase());

    // Candidate set. With a text query, FTS narrows first; without one, the
    // filters do. Either way the SQL only ever narrows -- ranking happens in
    // Rust so it stays testable and does not depend on SQLite's scoring.
    let mut sql = String::from(
        "SELECT f.file_id, f.name, f.normalized_name, f.extension, f.size,
                f.created_at, f.modified_at, f.is_directory, f.project_id, f.parent_directory
         FROM files f ",
    );
    let mut args: Vec<Value> = Vec::new();
    let mut where_parts: Vec<String> = Vec::new();

    if !toks.is_empty() {
        sql.push_str("JOIN files_fts ON files_fts.rowid = f.rowid ");
        where_parts.push("files_fts MATCH ?".into());
        args.push(Value::Text(fts_expr(&toks)));
    }
    if let Some(ext) = &want_ext {
        where_parts.push("f.extension = ?".into());
        args.push(Value::Text(ext.clone()));
    }
    if let Some(a) = q.modified_after {
        where_parts.push("f.modified_at >= ?".into());
        args.push(Value::Integer(a));
    }
    if let Some(b) = q.modified_before {
        where_parts.push("f.modified_at <= ?".into());
        args.push(Value::Integer(b));
    }
    if let Some(d) = q.is_directory {
        where_parts.push("f.is_directory = ?".into());
        args.push(Value::Integer(d as i64));
    }
    if !where_parts.is_empty() {
        sql.push_str("WHERE ");
        sql.push_str(&where_parts.join(" AND "));
    }
    // Cap the candidate set so a one-letter query cannot pull the whole index
    // into memory. Ranking then trims to `limit`.
    sql.push_str(" LIMIT 2000");

    let mut st = conn.prepare(&sql)?;
    let rows = st.query_map(params_from_iter(args.iter()), |r| {
        Ok(Candidate {
            file_id: r.get(0)?,
            name: r.get(1)?,
            normalized_name: r.get(2)?,
            extension: r.get(3)?,
            size: r.get(4)?,
            created_at: r.get(5)?,
            modified_at: r.get(6)?,
            is_directory: r.get::<_, i64>(7)? != 0,
            project_id: r.get(8)?,
            parent_directory: r.get(9)?,
        })
    })?;

    let now = super::models::now_secs();
    // (score, coverage, reasons, candidate)
    let mut scored: Vec<(f64, f64, Vec<String>, Candidate)> = Vec::new();
    let mut considered = 0usize;
    for c in rows {
        let c = c?;
        considered += 1;
        let sc = score(&c, &toks, want_ext.as_deref(), now);
        if sc.value > 0.0 {
            scored.push((sc.value, sc.coverage, sc.reasons, c));
        }
    }

    // Deterministic ordering: score, then newest, then id. Without the final
    // tiebreak two identically-scored files could swap between runs, which is
    // exactly the non-determinism the agent must not see.
    // The best-scoring candidate, remembered before any reordering, so the
    // recency path can tell whether the newest match is also a good match.
    if q.prefer_recent {
        scored.sort_by(|a, b| {
            let (sa, sb) = (a.0 >= STRONG_NAME_MATCH, b.0 >= STRONG_NAME_MATCH);
            sb.cmp(&sa)
                .then_with(|| {
                    if sa && sb {
                        // Among names that genuinely match, newest wins.
                        b.3.modified_at.cmp(&a.3.modified_at)
                    } else {
                        // Among the rest, the ordinary ranking still applies.
                        b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                    }
                })
                .then(a.3.file_id.cmp(&b.3.file_id))
        });
    } else {
        scored.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.3.modified_at.cmp(&a.3.modified_at))
                .then(a.3.file_id.cmp(&b.3.file_id))
        });
    }

    let strong = scored.iter().filter(|s| s.0 >= STRONG_NAME_MATCH).count();
    let ambiguous = if q.prefer_recent {
        // "my latest resume" has two readings whenever the newest file is not
        // also the best-named one: the newest thing, or the thing called
        // that. Rather than pick a winner between "newest" and "best match",
        // say so -- a superlative is not a licence to override the name the
        // user used.
        //
        // Measured: this is what keeps "get my newest budget" from delivering
        // `Project_Budget.xlsx` (newer, but a different thing) over
        // `Budget_2025.xlsx`.
        if strong == 0 {
            // Nothing matched the name well. "Newest" cannot rescue a request
            // that found nothing worth ordering, so judge it as usual.
            scored.len() >= 2 && (scored[0].0 - scored[1].0) < AMBIGUITY_MARGIN
        } else if strong >= 2 {
            // Two good matches saved within a day of each other are a real
            // tie: "the newest" does not choose between them either.
            let a = scored[0].3.modified_at.unwrap_or(0);
            let b = scored[1].3.modified_at.unwrap_or(0);
            (a - b).abs() < ONE_DAY
        } else {
            false
        }
    } else {
        scored.len() >= 2 && (scored[0].0 - scored[1].0) < AMBIGUITY_MARGIN
    };
    // Distinct from ambiguity on purpose. Ambiguity is "two candidates and no
    // way to choose"; this is "nothing here really answers the request", which
    // is the shape a misheard command takes -- one weak match and no runner-up
    // for the margin to measure against.
    let inconclusive = scored
        .first()
        .is_some_and(|(_, coverage, ..)| *coverage < MIN_QUERY_COVERAGE);

    let results = scored
        .into_iter()
        .take(limit)
        .map(|(s, _, reasons, c)| SearchHit {
            meta: FileMeta {
                file_id: c.file_id,
                name: c.name,
                extension: c.extension,
                size: c.size,
                created_at: c.created_at,
                modified_at: c.modified_at,
                is_directory: c.is_directory,
                project_id: c.project_id,
                parent_display: std::path::Path::new(&c.parent_directory)
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default(),
            },
            score: (s * 1000.0).round() / 1000.0,
            match_reasons: reasons,
        })
        .collect();

    Ok(SearchResults {
        results,
        ambiguous,
        inconclusive,
        total_considered: considered,
    })
}

/// Resolve an id to safe metadata. The ID is the API boundary: there is no
/// path-taking equivalent, deliberately.
pub fn get_file_metadata(conn: &Connection, file_id: &str) -> rusqlite::Result<Option<FileMeta>> {
    use rusqlite::OptionalExtension;
    conn.query_row(
        "SELECT file_id, name, extension, size, created_at, modified_at,
                is_directory, project_id, parent_directory
         FROM files WHERE file_id = ?1",
        [file_id],
        |r| {
            Ok(FileMeta {
                file_id: r.get(0)?,
                name: r.get(1)?,
                extension: r.get(2)?,
                size: r.get(3)?,
                created_at: r.get(4)?,
                modified_at: r.get(5)?,
                is_directory: r.get::<_, i64>(6)? != 0,
                project_id: r.get(7)?,
                parent_display: std::path::Path::new(&r.get::<_, String>(8)?)
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default(),
            })
        },
    )
    .optional()
}

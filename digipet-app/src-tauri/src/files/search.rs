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

/// Two candidates closer than this are reported as ambiguous.
///
/// 0.15 on a 0..1 scale: 0.95 vs 0.31 is a clear winner, 0.82 vs 0.80 is not.
/// Tuned to be forgiving -- asking the user "which one?" costs a second, and
/// delivering the wrong file costs their trust.
pub const AMBIGUITY_MARGIN: f64 = 0.15;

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
    toks.iter()
        .map(|t| format!("\"{t}\"*"))
        .collect::<Vec<_>>()
        .join(" OR ")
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
fn score(c: &Candidate, toks: &[String], want_ext: Option<&str>, now: i64) -> (f64, Vec<String>) {
    let mut reasons = Vec::new();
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
            let hits = toks
                .iter()
                .filter(|t| hay.iter().any(|h| h.starts_with(t.as_str())))
                .count();
            if hits > 0 {
                let frac = hits as f64 / toks.len() as f64;
                base = 0.35 + 0.35 * frac;
                reasons.push(if hits == toks.len() {
                    "all_tokens_match".into()
                } else {
                    format!("partial_token_match_{hits}_of_{}", toks.len())
                });
            }
        }
    } else {
        // No text query: filters alone decide, so everything starts level and
        // recency does the sorting.
        base = 0.5;
        reasons.push("filter_only".into());
    }

    if base == 0.0 {
        return (0.0, reasons);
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
    ((base + bonus).max(0.0), reasons)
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
    let mut scored: Vec<(f64, Vec<String>, Candidate)> = Vec::new();
    let mut considered = 0usize;
    for c in rows {
        let c = c?;
        considered += 1;
        let (s, reasons) = score(&c, &toks, want_ext.as_deref(), now);
        if s > 0.0 {
            scored.push((s, reasons, c));
        }
    }

    // Deterministic ordering: score, then newest, then id. Without the final
    // tiebreak two identically-scored files could swap between runs, which is
    // exactly the non-determinism the agent must not see.
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(b.2.modified_at.cmp(&a.2.modified_at))
            .then(a.2.file_id.cmp(&b.2.file_id))
    });

    let ambiguous = scored.len() >= 2 && (scored[0].0 - scored[1].0) < AMBIGUITY_MARGIN;

    let results = scored
        .into_iter()
        .take(limit)
        .map(|(s, reasons, c)| SearchHit {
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

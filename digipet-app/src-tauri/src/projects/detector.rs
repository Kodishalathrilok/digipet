//! Project detection from indexed metadata.
//!
//! Filesystem structure only. Nothing here opens a file, parses a manifest, or
//! executes anything -- no npm, no cargo, no python, no shell. A project is
//! inferred from which marker names sit in a directory, and nothing more.
//!
//! Detection runs against the `files` table rather than re-walking the disk,
//! so it costs one query over data already gathered.

use std::collections::HashMap;
use std::path::PathBuf;

use rusqlite::Connection;

use super::models::{ProjectKind, ProjectRecord};
use crate::files::models::{new_project_id, normalize_name, now_secs};

/// Marker -> what it implies. Order matters only for naming the type; a
/// directory can carry several.
pub const INDICATORS: [(&str, ProjectKind); 9] = [
    ("cargo.toml", ProjectKind::Rust),
    ("pyproject.toml", ProjectKind::Python),
    ("requirements.txt", ProjectKind::Python),
    ("package.json", ProjectKind::Node),
    ("pom.xml", ProjectKind::Java),
    ("build.gradle", ProjectKind::Java),
    ("go.mod", ProjectKind::Go),
    (".git", ProjectKind::Git),
    ("*.sln", ProjectKind::DotNet),
];

/// Pick the project type from everything found in a directory.
///
/// `.git` is deliberately the weakest signal: almost every project has one, so
/// it says "this is a project" but nothing about what kind. A language marker
/// always wins over it.
pub fn classify(found: &[String]) -> ProjectKind {
    let has = |n: &str| found.iter().any(|f| f == n);
    if has("cargo.toml") {
        ProjectKind::Rust
    } else if has("pyproject.toml") || has("requirements.txt") {
        ProjectKind::Python
    } else if has("package.json") {
        ProjectKind::Node
    } else if has("pom.xml") || has("build.gradle") {
        ProjectKind::Java
    } else if has("go.mod") {
        ProjectKind::Go
    } else if found
        .iter()
        .any(|f| f.ends_with(".sln") || f.ends_with(".csproj"))
    {
        ProjectKind::DotNet
    } else if has(".git") {
        ProjectKind::Git
    } else {
        ProjectKind::Unknown
    }
}

/// Scan the index for project roots and refresh the `projects` table.
///
/// Returns how many projects are known afterwards.
pub fn detect(conn: &Connection) -> rusqlite::Result<usize> {
    // Every indexed entry whose name is a marker. Grouping by parent gives the
    // candidate roots directly.
    let mut st = conn.prepare(
        "SELECT parent_directory, lower(name)
         FROM files
         WHERE lower(name) IN ('cargo.toml','pyproject.toml','requirements.txt',
                               'package.json','pom.xml','build.gradle','go.mod','.git')
            OR lower(name) LIKE '%.sln'
            OR lower(name) LIKE '%.csproj'",
    )?;
    let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;

    let mut by_dir: HashMap<String, Vec<String>> = HashMap::new();
    for row in rows {
        let (dir, name) = row?;
        by_dir.entry(dir).or_default().push(name);
    }

    let now = now_secs();
    for (dir, mut found) in by_dir {
        found.sort();
        found.dedup();
        let kind = classify(&found);
        if kind == ProjectKind::Unknown {
            continue;
        }
        let path = PathBuf::from(&dir);
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| dir.clone());

        // Modification time of the directory itself, if the index has it.
        let modified: Option<i64> = conn
            .query_row(
                "SELECT modified_at FROM files WHERE resolved_path = ?1",
                [&dir],
                |r| r.get(0),
            )
            .ok();

        let indicators = serde_json::to_string(&found).unwrap_or_else(|_| "[]".into());

        // Keyed on root_directory so a rescan refreshes rather than duplicates.
        let existing: Option<String> = conn
            .query_row(
                "SELECT project_id FROM projects WHERE root_directory = ?1",
                [&dir],
                |r| r.get(0),
            )
            .ok();

        let project_id = match existing {
            Some(id) => {
                conn.execute(
                    "UPDATE projects SET name=?1, project_type=?2, indicators=?3,
                        modified_at=?4, indexed_at=?5 WHERE project_id=?6",
                    rusqlite::params![name, kind.as_str(), indicators, modified, now, id],
                )?;
                id
            }
            None => {
                let id = new_project_id();
                conn.execute(
                    "INSERT INTO projects (project_id, name, root_directory, project_type,
                        indicators, modified_at, indexed_at)
                     VALUES (?1,?2,?3,?4,?5,?6,?7)",
                    rusqlite::params![id, name, dir, kind.as_str(), indicators, modified, now],
                )?;
                id
            }
        };

        // Tag everything under the project root. Prefix comparison on the
        // stored key via substr, rather than LIKE, so a path containing % or _
        // cannot behave as a wildcard.
        let prefix_len = dir.chars().count() as i64;
        conn.execute(
            "UPDATE files SET project_id = ?1
             WHERE substr(resolved_path, 1, ?2) = ?3",
            rusqlite::params![project_id, prefix_len, dir],
        )?;
    }

    conn.query_row("SELECT COUNT(*) FROM projects", [], |r| r.get::<_, i64>(0))
        .map(|n| n as usize)
}

/// Deterministic project search over name and type.
pub fn search_projects(
    conn: &Connection,
    query: &str,
    limit: usize,
) -> rusqlite::Result<Vec<ProjectRecord>> {
    let mut st = conn.prepare(
        "SELECT project_id, name, root_directory, project_type, indicators,
                modified_at, indexed_at
         FROM projects",
    )?;
    let rows = st.query_map([], |r| {
        Ok(ProjectRecord {
            project_id: r.get(0)?,
            name: r.get(1)?,
            root_directory: PathBuf::from(r.get::<_, String>(2)?),
            project_type: r.get(3)?,
            indicators: r.get(4)?,
            modified_at: r.get(5)?,
            indexed_at: r.get(6)?,
        })
    })?;

    let toks: Vec<String> = normalize_name(query)
        .split_whitespace()
        .map(|s| s.to_string())
        .collect();

    let mut scored: Vec<(f64, ProjectRecord)> = Vec::new();
    for row in rows {
        let p = row?;
        let name_n = normalize_name(&p.name);
        let type_n = p.project_type.clone().unwrap_or_default();

        let s = if toks.is_empty() {
            0.5
        } else if name_n == toks.join(" ") {
            1.0
        } else if name_n.starts_with(&toks.join(" ")) {
            0.8
        } else {
            // "python project" should find a Python project even when the
            // directory is called something else entirely.
            let name_hits = toks
                .iter()
                .filter(|t| name_n.split_whitespace().any(|w| w.starts_with(t.as_str())))
                .count();
            let type_hit = toks.iter().any(|t| &type_n == t) as usize;
            if name_hits == 0 && type_hit == 0 {
                0.0
            } else {
                0.4 * (name_hits as f64 / toks.len() as f64) + 0.5 * type_hit as f64
            }
        };
        if s > 0.0 {
            scored.push((s, p));
        }
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(b.1.modified_at.cmp(&a.1.modified_at))
            .then(a.1.project_id.cmp(&b.1.project_id))
    });
    Ok(scored.into_iter().take(limit).map(|(_, p)| p).collect())
}

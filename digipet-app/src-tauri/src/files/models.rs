//! Data the file layer stores and hands out.
//!
//! Note what leaves this module and what does not. `FileRecord` carries a
//! `resolved_path`, but that field is internal: the AI-facing surface is
//! `FileMeta`, which has an id and safe metadata and no path at all. Keeping
//! those as separate types means exposing a path is a deliberate act, not an
//! accident of adding a field to a struct that happens to be serialised.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Application-level identifiers. Stable, opaque, and what the agent works in.
pub fn new_file_id() -> String {
    format!("f_{}", uuid::Uuid::new_v4().simple())
}
pub fn new_root_id() -> String {
    format!("r_{}", uuid::Uuid::new_v4().simple())
}
pub fn new_project_id() -> String {
    format!("p_{}", uuid::Uuid::new_v4().simple())
}
pub fn new_delivery_id() -> String {
    format!("d_{}", uuid::Uuid::new_v4().simple())
}

/// Unix seconds. SQLite stores integers; `SystemTime` does not round-trip.
pub fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Fold a filename into the form searches are matched against.
///
/// Lowercase, and every run of non-alphanumeric characters becomes a single
/// space, so `Thrilok_Resume-v2.pdf` and `thrilok resume v2` normalise
/// together. Ranking is a later step; this is only the stored form.
pub fn normalize_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_sep = true;
    for ch in name.chars() {
        if ch.is_alphanumeric() {
            for l in ch.to_lowercase() {
                out.push(l);
            }
            prev_sep = false;
        } else if !prev_sep {
            out.push(' ');
            prev_sep = true;
        }
    }
    out.trim_end().to_string()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootRecord {
    pub root_id: String,
    /// "Desktop" | "Documents" | "Downloads" | "custom"
    pub kind: String,
    /// Canonical verbatim path. Internal.
    pub resolved_path: PathBuf,
    pub enabled: bool,
    pub added_at: i64,
}

/// A row in `files`. Internal -- carries a real path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRecord {
    pub file_id: String,
    pub root_id: String,
    pub name: String,
    pub normalized_name: String,
    pub resolved_path: PathBuf,
    pub extension: Option<String>,
    pub size: Option<i64>,
    pub created_at: Option<i64>,
    pub modified_at: Option<i64>,
    pub parent_directory: PathBuf,
    pub is_directory: bool,
    pub indexed_at: i64,
    pub project_id: Option<String>,
}

impl FileRecord {
    /// Build a record from a path plus its metadata. Does not touch the disk.
    pub fn from_parts(root_id: &str, path: &std::path::Path, md: &std::fs::Metadata) -> FileRecord {
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let extension = if md.is_dir() {
            None
        } else {
            path.extension()
                .map(|s| s.to_string_lossy().to_lowercase())
                .filter(|s| !s.is_empty())
        };
        let secs = |t: std::io::Result<std::time::SystemTime>| -> Option<i64> {
            t.ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs() as i64)
        };
        FileRecord {
            file_id: new_file_id(),
            root_id: root_id.to_string(),
            normalized_name: normalize_name(&name),
            name,
            resolved_path: path.to_path_buf(),
            extension,
            size: if md.is_dir() {
                None
            } else {
                Some(md.len() as i64)
            },
            created_at: secs(md.created()),
            modified_at: secs(md.modified()),
            parent_directory: path.parent().map(|p| p.to_path_buf()).unwrap_or_default(),
            is_directory: md.is_dir(),
            indexed_at: now_secs(),
            project_id: None,
        }
    }
}

/// What the future AI agent is allowed to see. **No path.**
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileMeta {
    pub file_id: String,
    pub name: String,
    pub extension: Option<String>,
    pub size: Option<i64>,
    pub created_at: Option<i64>,
    pub modified_at: Option<i64>,
    pub is_directory: bool,
    pub project_id: Option<String>,
    /// Display-only parent, for disambiguating two files with the same name.
    /// Never a verbatim path, and never accepted back as input.
    pub parent_display: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexState {
    NotStarted,
    Indexing,
    Complete,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStatus {
    pub state: IndexState,
    pub roots: usize,
    pub files_seen: u64,
    pub directories_seen: u64,
    pub files_indexed: u64,
    pub skipped: u64,
    pub errors: u64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
    pub last_error: Option<String>,
}

impl Default for IndexStatus {
    fn default() -> Self {
        IndexStatus {
            state: IndexState::NotStarted,
            roots: 0,
            files_seen: 0,
            directories_seen: 0,
            files_indexed: 0,
            skipped: 0,
            errors: 0,
            started_at: None,
            finished_at: None,
            last_error: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalisation_folds_separators() {
        assert_eq!(
            normalize_name("Thrilok_Resume-v2.pdf"),
            "thrilok resume v2 pdf"
        );
        assert_eq!(normalize_name("My  Report .DOCX"), "my report docx");
        assert_eq!(normalize_name("já-vu"), "já vu");
        assert_eq!(normalize_name("___"), "");
    }

    #[test]
    fn ids_are_prefixed_and_unique() {
        let a = new_file_id();
        let b = new_file_id();
        assert!(a.starts_with("f_"));
        assert_ne!(a, b);
        assert!(new_root_id().starts_with("r_"));
        assert!(new_project_id().starts_with("p_"));
        assert!(new_delivery_id().starts_with("d_"));
    }
}

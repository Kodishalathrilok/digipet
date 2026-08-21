//! Project entities.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProjectKind {
    Rust,
    Python,
    Node,
    Java,
    Go,
    DotNet,
    /// Version-controlled, but no language marker to be more specific.
    Git,
    Unknown,
}

impl ProjectKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ProjectKind::Rust => "rust",
            ProjectKind::Python => "python",
            ProjectKind::Node => "node",
            ProjectKind::Java => "java",
            ProjectKind::Go => "go",
            ProjectKind::DotNet => "dotnet",
            ProjectKind::Git => "git",
            ProjectKind::Unknown => "unknown",
        }
    }
}

/// Internal record. Carries a path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectRecord {
    pub project_id: String,
    pub name: String,
    pub root_directory: PathBuf,
    pub project_type: Option<String>,
    /// JSON array of the marker names found.
    pub indicators: String,
    pub modified_at: Option<i64>,
    pub indexed_at: i64,
}

/// Agent-facing view. No path.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProjectMeta {
    pub project_id: String,
    pub name: String,
    pub project_type: Option<String>,
    pub modified_at: Option<i64>,
    pub indicators: Vec<String>,
}

impl From<&ProjectRecord> for ProjectMeta {
    fn from(p: &ProjectRecord) -> ProjectMeta {
        ProjectMeta {
            project_id: p.project_id.clone(),
            name: p.name.clone(),
            project_type: p.project_type.clone(),
            modified_at: p.modified_at,
            indicators: serde_json::from_str(&p.indicators).unwrap_or_default(),
        }
    }
}

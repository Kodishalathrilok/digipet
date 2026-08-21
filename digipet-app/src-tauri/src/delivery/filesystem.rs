//! The actual file operation.
//!
//! Two rules shape everything here:
//!
//! * **Never overwrite.** A colliding name becomes `file (1).pdf`, not a
//!   replaced document. Silently destroying something the user already had is
//!   the worst outcome this feature can produce.
//! * **Never leave a half-file.** The copy goes to a temporary name in the
//!   destination directory and is renamed into place only once it is complete,
//!   so an interrupted copy leaves a stray temp file rather than a plausible-
//!   looking truncated document.

use std::path::{Path, PathBuf};

use crate::known_folders::Root;
use crate::safepath::{self, Policy};

#[derive(Debug)]
pub enum DeliveryError {
    SourceMissing(String),
    SourceRejected(String),
    DestinationRejected(String),
    Io(String),
}

impl std::fmt::Display for DeliveryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeliveryError::SourceMissing(s) => write!(f, "source no longer exists: {s}"),
            DeliveryError::SourceRejected(s) => write!(f, "source rejected: {s}"),
            DeliveryError::DestinationRejected(s) => write!(f, "destination rejected: {s}"),
            DeliveryError::Io(s) => write!(f, "copy failed: {s}"),
        }
    }
}

/// Split "report.tar.gz" into ("report.tar", ".gz") -- only the final
/// extension is preserved, which is what Explorer does when it deduplicates.
fn split_name(name: &str) -> (String, String) {
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => (stem.to_string(), format!(".{ext}")),
        _ => (name.to_string(), String::new()),
    }
}

/// First free name in `dir`: `name`, then `name (1)`, `name (2)`, ...
pub fn unique_name(dir: &Path, name: &str) -> PathBuf {
    let candidate = dir.join(name);
    if !candidate.exists() {
        return candidate;
    }
    let (stem, ext) = split_name(name);
    for n in 1..10_000 {
        let c = dir.join(format!("{stem} ({n}){ext}"));
        if !c.exists() {
            return c;
        }
    }
    // Pathological; fall back to something that cannot collide.
    dir.join(format!("{stem} ({}){ext}", uuid::Uuid::new_v4().simple()))
}

/// Copy `source` into `dest_dir`, validating both ends first.
///
/// Returns the path actually written. The source is never modified, moved or
/// deleted -- this is a copy, and the operation type exists so that stays a
/// deliberate choice rather than an assumption baked into the code.
pub fn deliver_copy(
    source: &Path,
    dest_dir: &Path,
    roots: &[Root],
) -> Result<PathBuf, DeliveryError> {
    // Re-validate the source even though it came out of our own database. The
    // row could have been written before the file moved, and a path is only
    // trustworthy at the moment it is checked.
    let src = safepath::validate(source, roots, Policy::Read).map_err(|e| match e {
        safepath::PathRejection::NotFound => {
            DeliveryError::SourceMissing(safepath::display_path(source).display().to_string())
        }
        other => DeliveryError::SourceRejected(other.to_string()),
    })?;

    if src.is_dir() {
        return Err(DeliveryError::SourceRejected(
            "delivering a directory is not supported".into(),
        ));
    }

    let dir = safepath::validate(dest_dir, roots, Policy::WriteInto)
        .map_err(|e| DeliveryError::DestinationRejected(e.to_string()))?;

    let name = src
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .ok_or_else(|| DeliveryError::SourceRejected("source has no file name".into()))?;

    let final_path = unique_name(&dir, &name);
    let tmp = dir.join(format!(".digipet-{}.tmp", uuid::Uuid::new_v4().simple()));

    if let Err(e) = std::fs::copy(&src, &tmp) {
        let _ = std::fs::remove_file(&tmp);
        return Err(DeliveryError::Io(e.to_string()));
    }
    if let Err(e) = std::fs::rename(&tmp, &final_path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(DeliveryError::Io(e.to_string()));
    }

    // Only claim success if the file is genuinely there.
    if !final_path.exists() {
        return Err(DeliveryError::Io(
            "destination file missing after rename".into(),
        ));
    }
    Ok(final_path)
}

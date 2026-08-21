//! Path validation for the Recycle Bin command.
//!
//! The threat model is not "a malicious user" -- it is "the frontend, or a
//! future feature, hands us a path we did not expect". A companion app that
//! can recycle arbitrary paths on request is one bug away from being a
//! destructive tool, so the Rust side refuses anything it cannot justify.
//!
//! Order of operations matters and is the whole point:
//!
//!   1. reject obvious traversal syntax up front (clear error, cheap)
//!   2. canonicalise -- this resolves symlinks, junctions, `..`, and short
//!      8.3 names, and fails if the target does not exist
//!   3. re-validate the *resolved* target against the allowlist
//!
//! Validating before resolving would be the classic mistake: a symlink at an
//! allowed path can point anywhere, so a check performed on the link path
//! tells you nothing about what actually gets deleted.

use std::path::{Component, Path, PathBuf};

#[derive(Debug, PartialEq)]
pub enum PathRejection {
    Traversal,
    NotFound,
    OutsideAllowlist,
    IsAllowlistRoot,
    EmptyAllowlist,
}

impl std::fmt::Display for PathRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            PathRejection::Traversal => "path contains traversal components",
            PathRejection::NotFound => "path does not exist or cannot be resolved",
            PathRejection::OutsideAllowlist => "resolved path is outside the allowed folders",
            PathRejection::IsAllowlistRoot => "refusing to recycle an allowlist root itself",
            PathRejection::EmptyAllowlist => "no allowed folders are configured",
        };
        f.write_str(s)
    }
}

/// Strip the Windows `\\?\` extended-length prefix that `canonicalize` adds,
/// so comparisons and error messages stay readable. Comparison is done on
/// canonicalised values on both sides, so this is cosmetic-but-consistent.
fn strip_verbatim(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        p.to_path_buf()
    }
}

/// Case-insensitive path comparison, which is what Windows actually does.
fn same(a: &Path, b: &Path) -> bool {
    a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
}

fn starts_with_ci(child: &Path, root: &Path) -> bool {
    let c: Vec<String> = child
        .components()
        .map(|x| x.as_os_str().to_string_lossy().to_lowercase())
        .collect();
    let r: Vec<String> = root
        .components()
        .map(|x| x.as_os_str().to_string_lossy().to_lowercase())
        .collect();
    // Component-wise, so "C:\DataBackup" is not treated as being inside
    // "C:\Data" the way a naive string prefix test would.
    r.len() <= c.len() && c[..r.len()] == r[..]
}

/// Validate `candidate` against `allowlist`, returning the resolved path.
pub fn validate(candidate: &Path, allowlist: &[PathBuf]) -> Result<PathBuf, PathRejection> {
    if allowlist.is_empty() {
        return Err(PathRejection::EmptyAllowlist);
    }

    // 1. Reject traversal syntax before touching the filesystem.
    if candidate
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(PathRejection::Traversal);
    }

    // 2. Resolve. This follows symlinks and junctions to their real target.
    let resolved = candidate
        .canonicalize()
        .map(|p| strip_verbatim(&p))
        .map_err(|_| PathRejection::NotFound)?;

    // 3. Re-validate the resolved target.
    for root in allowlist {
        let Ok(root_real) = root.canonicalize().map(|p| strip_verbatim(&p)) else {
            continue;
        };
        if same(&resolved, &root_real) {
            return Err(PathRejection::IsAllowlistRoot);
        }
        if starts_with_ci(&resolved, &root_real) {
            return Ok(resolved);
        }
    }
    Err(PathRejection::OutsideAllowlist)
}

/// The folders this spike is willing to touch. Deliberately narrow.
pub fn default_allowlist() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(home) = std::env::var_os("USERPROFILE") {
        let home = PathBuf::from(home);
        v.push(home.join("Downloads"));
        v.push(home.join("Desktop"));
    }
    // The spike's own scratch folder, so the drop flow is testable without
    // pointing it at anything real.
    v.push(PathBuf::from(r"C:\dev\digipet\droptest"));
    v.into_iter().filter(|p| p.exists()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn tmp() -> PathBuf {
        let d = std::env::temp_dir().join(format!("digipet-safepath-{}", std::process::id()));
        let _ = fs::create_dir_all(&d);
        d
    }

    #[test]
    fn accepts_a_file_inside_an_allowed_root() {
        let root = tmp();
        let f = root.join("ok.txt");
        fs::write(&f, b"x").unwrap();
        assert!(validate(&f, &[root.clone()]).is_ok());
    }

    #[test]
    fn rejects_traversal_syntax() {
        let root = tmp();
        let f = root.join("..").join("escape.txt");
        assert_eq!(validate(&f, &[root]), Err(PathRejection::Traversal));
    }

    #[test]
    fn rejects_a_path_outside_the_allowlist() {
        let root = tmp();
        let outside = root.join("outside.txt");
        fs::write(&outside, b"x").unwrap();
        let other = root.join("allowed-only");
        fs::create_dir_all(&other).unwrap();
        assert_eq!(
            validate(&outside, &[other]),
            Err(PathRejection::OutsideAllowlist)
        );
    }

    #[test]
    fn rejects_the_root_itself() {
        let root = tmp();
        assert_eq!(
            validate(&root, &[root.clone()]),
            Err(PathRejection::IsAllowlistRoot)
        );
    }

    #[test]
    fn rejects_a_missing_path() {
        let root = tmp();
        assert_eq!(
            validate(&root.join("nope.txt"), &[root]),
            Err(PathRejection::NotFound)
        );
    }

    #[test]
    fn sibling_prefix_is_not_inside_root() {
        // "C:\Data" must not be considered a parent of "C:\DataBackup".
        let base = tmp();
        let root = base.join("Data");
        let sibling = base.join("DataBackup");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&sibling).unwrap();
        let f = sibling.join("f.txt");
        fs::write(&f, b"x").unwrap();
        assert_eq!(
            validate(&f, &[root]),
            Err(PathRejection::OutsideAllowlist)
        );
    }

    #[test]
    fn rejects_empty_allowlist() {
        let root = tmp();
        let f = root.join("ok.txt");
        fs::write(&f, b"x").unwrap();
        assert_eq!(validate(&f, &[]), Err(PathRejection::EmptyAllowlist));
    }
}

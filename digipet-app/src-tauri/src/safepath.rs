//! Path validation for every filesystem operation the app performs.
//!
//! The threat model is not "a malicious user" -- it is "the frontend, or a
//! future AI agent, hands us a path we did not expect". An app that can act on
//! arbitrary paths on request is one bug away from being a destructive tool,
//! so the Rust side refuses anything it cannot justify.
//!
//! Order of operations matters and is the whole point:
//!
//!   1. reject obvious traversal syntax up front (clear error, cheap)
//!   2. canonicalise -- resolves symlinks, junctions, `..` and 8.3 short names,
//!      and fails if the target does not exist
//!   3. re-validate the *resolved* target against the resolved roots
//!
//! Validating before resolving is the classic mistake: a symlink sitting at an
//! allowed path can point anywhere, so a check performed on the link path
//! tells you nothing about what actually gets touched.
//!
//! Paths are held in canonical Windows verbatim (`\\?\`) form throughout.
//! Stripping that prefix internally would reintroduce the MAX_PATH limit, so
//! it is stripped only by `display_path`, at UI and log boundaries.

use std::path::{Component, Path, PathBuf};

use crate::known_folders::Root;

/// What the caller intends to do, which decides whether a root itself is a
/// legitimate target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Read or index. The root itself is a valid target -- we index Documents.
    Read,
    /// Deliver a file into a location. The root itself is a valid destination
    /// -- the Desktop is exactly where things get delivered.
    WriteInto,
    /// Send to the Recycle Bin. The root itself is NOT a valid target;
    /// recycling the whole of Documents is never what anyone meant.
    Recycle,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PathRejection {
    Traversal,
    NotFound,
    OutsideRoots,
    IsRoot,
    NoRoots,
}

impl std::fmt::Display for PathRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            PathRejection::Traversal => "path contains traversal components",
            PathRejection::NotFound => "path does not exist or cannot be resolved",
            PathRejection::OutsideRoots => "resolved path is outside the allowed folders",
            PathRejection::IsRoot => "refusing to recycle a root folder itself",
            PathRejection::NoRoots => "no allowed folders are configured",
        };
        f.write_str(s)
    }
}

/// Drop the extended-length prefix for humans. Display only -- never feed the
/// result back into validation or storage.
pub fn display_path(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        p.to_path_buf()
    }
}

/// Case-insensitive component list. Windows is case-insensitive, and comparing
/// whole components is what stops `C:\Data` authorising `C:\DataBackup` -- a
/// string-prefix test would happily accept it.
fn components_ci(p: &Path) -> Vec<String> {
    p.components()
        .map(|c| c.as_os_str().to_string_lossy().to_lowercase())
        .collect()
}

fn is_same(a: &Path, b: &Path) -> bool {
    components_ci(a) == components_ci(b)
}

/// Canonicalise each root once.
///
/// `validate` re-canonicalises on every call, which is fine for a handful of
/// interactive operations but not for an indexer touching thousands of paths.
/// The indexer resolves once with this and then uses `contains`, so both share
/// exactly one containment implementation -- there is no second security model.
pub fn resolve_roots(roots: &[Root]) -> Vec<PathBuf> {
    roots
        .iter()
        .filter_map(|r| r.path.canonicalize().ok())
        .collect()
}

/// Is an already-resolved path inside any already-resolved root?
pub fn contains(resolved_roots: &[PathBuf], resolved: &Path) -> bool {
    resolved_roots.iter().any(|r| is_inside(resolved, r))
}

fn is_inside(child: &Path, root: &Path) -> bool {
    let c = components_ci(child);
    let r = components_ci(root);
    r.len() <= c.len() && c[..r.len()] == r[..]
}

/// Does this path contain a parent-directory hop?
///
/// Checking for `Component::ParentDir` alone is not enough. Rust performs no
/// normalisation on verbatim (`\?\`) paths -- they are handed to the OS
/// uninterpreted -- so a `..` inside one arrives as `Component::Normal("..")`
/// and slips straight past a ParentDir match. Since every path we handle is
/// canonical and therefore verbatim, that was the common case, not the rare
/// one. Match the literal text as well.
fn has_traversal(p: &Path) -> bool {
    p.components().any(|c| match c {
        Component::ParentDir => true,
        Component::Normal(s) => s == std::ffi::OsStr::new(".."),
        _ => false,
    })
}

/// Validate `candidate` under `policy`, returning the resolved verbatim path.
pub fn validate(
    candidate: &Path,
    roots: &[Root],
    policy: Policy,
) -> Result<PathBuf, PathRejection> {
    if roots.is_empty() {
        return Err(PathRejection::NoRoots);
    }

    // 1. Syntactic traversal, rejected before touching the filesystem so the
    //    error is clear. Canonicalisation would also defeat it, but silently.
    if has_traversal(candidate) {
        return Err(PathRejection::Traversal);
    }

    // 2. Resolve. Follows symlinks, junctions and every other reparse point to
    //    the real target, so an escape cannot survive step 3.
    let resolved = candidate
        .canonicalize()
        .map_err(|_| PathRejection::NotFound)?;

    // 3. Re-validate the RESOLVED target against RESOLVED roots.
    for root in roots {
        let Ok(root_real) = root.path.canonicalize() else {
            continue;
        };
        if is_same(&resolved, &root_real) {
            return match policy {
                Policy::Read | Policy::WriteInto => Ok(resolved),
                Policy::Recycle => Err(PathRejection::IsRoot),
            };
        }
        if is_inside(&resolved, &root_real) {
            return Ok(resolved);
        }
    }
    Err(PathRejection::OutsideRoots)
}

/// Validate a destination that does not exist yet -- the file about to be
/// delivered. Its PARENT must resolve inside a root; the leaf is then joined.
///
/// `canonicalize` requires the target to exist, so a not-yet-written file can
/// never be validated directly. Validating the parent and re-attaching a leaf
/// that is checked to be a single normal component preserves the guarantee.
pub fn validate_new_file(
    parent: &Path,
    file_name: &std::ffi::OsStr,
    roots: &[Root],
) -> Result<PathBuf, PathRejection> {
    let name = Path::new(file_name);
    let mut comps = name.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(s)), None) if s != std::ffi::OsStr::new("..") => {}
        _ => return Err(PathRejection::Traversal),
    }
    let dir = validate(parent, roots, Policy::WriteInto)?;
    Ok(dir.join(file_name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::known_folders::FolderKind;
    use std::fs;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("digipet-safepath-{}-{tag}", std::process::id()));
        let _ = fs::create_dir_all(&d);
        d.canonicalize().unwrap()
    }

    fn roots(paths: &[&Path]) -> Vec<Root> {
        paths
            .iter()
            .filter_map(|p| Root::custom(p.to_path_buf()))
            .collect()
    }

    // ----------------------------------------------------------- roots

    #[test]
    fn read_allows_the_root_itself() {
        let r = tmp("read-root");
        assert!(validate(&r, &roots(&[&r]), Policy::Read).is_ok());
    }

    #[test]
    fn write_into_allows_the_root_itself() {
        let r = tmp("write-root");
        assert!(validate(&r, &roots(&[&r]), Policy::WriteInto).is_ok());
    }

    #[test]
    fn recycle_still_refuses_the_root_itself() {
        let r = tmp("recycle-root");
        assert_eq!(
            validate(&r, &roots(&[&r]), Policy::Recycle),
            Err(PathRejection::IsRoot)
        );
    }

    #[test]
    fn a_child_is_valid_under_every_policy() {
        let r = tmp("child");
        let f = r.join("ok.txt");
        fs::write(&f, b"x").unwrap();
        for p in [Policy::Read, Policy::WriteInto, Policy::Recycle] {
            assert!(validate(&f, &roots(&[&r]), p).is_ok(), "{p:?}");
        }
    }

    // ----------------------------------------------------------- escapes

    /// A `..` hop out of a root must never be authorised. Which rejection you
    /// get depends on the path's form, and both are correct:
    ///
    ///   * non-verbatim -- caught syntactically as Traversal (below)
    ///   * verbatim     -- `PathBuf::join("..")` eagerly pops the previous
    ///                     component, so no `..` survives to be detected; the
    ///                     escape is caught by re-validating the RESOLVED path
    ///                     against the roots
    ///
    /// The second case is the one that actually applies in this codebase,
    /// because every stored path is canonical and therefore verbatim.
    #[test]
    fn verbatim_parent_hop_lands_outside_the_root_and_is_rejected() {
        let base = tmp("trav");
        let root = base.join("root");
        let sibling = base.join("sibling");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&sibling).unwrap();
        let secret = sibling.join("secret.txt");
        fs::write(&secret, b"x").unwrap();

        let root_canon = root.canonicalize().unwrap();

        // ..\sibling\secret.txt from inside the root.
        let hop = root_canon.join("..").join("sibling").join("secret.txt");
        assert_eq!(
            validate(&hop, &roots(&[&root]), Policy::Read),
            Err(PathRejection::OutsideRoots),
            "a parent hop out of a root must not be authorised"
        );
    }

    #[test]
    fn rejects_traversal_in_a_non_verbatim_path() {
        let r = tmp("trav2");
        let plain = display_path(&r).join("..").join("x");
        assert_eq!(
            validate(&plain, &roots(&[&r]), Policy::Read),
            Err(PathRejection::Traversal)
        );
    }

    #[test]
    fn rejects_a_path_outside_the_roots() {
        let base = tmp("outside");
        let root = base.join("allowed");
        let other = base.join("elsewhere");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&other).unwrap();
        let f = other.join("f.txt");
        fs::write(&f, b"x").unwrap();
        assert_eq!(
            validate(&f, &roots(&[&root]), Policy::Read),
            Err(PathRejection::OutsideRoots)
        );
    }

    #[test]
    fn sibling_prefix_is_not_inside_root() {
        // C:\Data must not authorise C:\DataBackup.
        let base = tmp("sibling");
        let root = base.join("Data");
        let sibling = base.join("DataBackup");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&sibling).unwrap();
        let f = sibling.join("f.txt");
        fs::write(&f, b"x").unwrap();
        assert_eq!(
            validate(&f, &roots(&[&root]), Policy::Read),
            Err(PathRejection::OutsideRoots)
        );
    }

    #[test]
    fn rejects_a_missing_path() {
        let r = tmp("missing");
        assert_eq!(
            validate(&r.join("nope.txt"), &roots(&[&r]), Policy::Read),
            Err(PathRejection::NotFound)
        );
    }

    #[test]
    fn rejects_when_no_roots_are_configured() {
        let r = tmp("noroots");
        let f = r.join("f.txt");
        fs::write(&f, b"x").unwrap();
        assert_eq!(validate(&f, &[], Policy::Read), Err(PathRejection::NoRoots));
    }

    /// A symlink INSIDE a root pointing OUTSIDE it must not authorise the
    /// target. Creating one needs Developer Mode or admin; the test skips
    /// loudly rather than passing silently when it cannot.
    #[test]
    fn symlink_escape_is_rejected() {
        let base = tmp("symlink");
        let root = base.join("root");
        let outside = base.join("outside");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&outside).unwrap();
        let secret = outside.join("secret.txt");
        fs::write(&secret, b"x").unwrap();

        let link = root.join("link.txt");
        let _ = fs::remove_file(&link);
        #[cfg(windows)]
        let made = std::os::windows::fs::symlink_file(&secret, &link).is_ok();
        #[cfg(not(windows))]
        let made = std::os::unix::fs::symlink(&secret, &link).is_ok();
        if !made {
            eprintln!("SKIPPED symlink_escape_is_rejected: needs Developer Mode or admin");
            return;
        }
        assert_eq!(
            validate(&link, &roots(&[&root]), Policy::Read),
            Err(PathRejection::OutsideRoots),
            "a symlink inside a root must not authorise its target outside"
        );
    }

    /// Same for a directory junction. Unlike a symlink this needs no privilege
    /// on Windows, which makes it the escape most likely to be used in anger.
    #[test]
    #[cfg(windows)]
    fn junction_escape_is_rejected() {
        let base = tmp("junction");
        let root = base.join("root");
        let outside = base.join("outside");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), b"x").unwrap();

        let jdir = root.join("j");
        let _ = fs::remove_dir_all(&jdir);
        let ok = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&jdir)
            .arg(&outside)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !ok {
            eprintln!("SKIPPED junction_escape_is_rejected: mklink /J unavailable");
            return;
        }
        assert_eq!(
            validate(&jdir.join("secret.txt"), &roots(&[&root]), Policy::Read),
            Err(PathRejection::OutsideRoots),
            "a junction inside a root must not authorise its target outside"
        );
    }

    // ----------------------------------------------------------- long paths

    #[test]
    fn long_paths_are_supported_and_stay_verbatim() {
        let base = tmp("longpath");
        let mut deep = base.clone();
        for i in 0..12 {
            deep = deep.join(format!("segment-{i:02}-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"));
        }
        if fs::create_dir_all(&deep).is_err() {
            eprintln!("SKIPPED long_paths: filesystem refused the depth");
            return;
        }
        let f = deep.join("deep.txt");
        if fs::write(&f, b"x").is_err() {
            eprintln!("SKIPPED long_paths: write refused");
            return;
        }
        assert!(
            f.to_string_lossy().len() > 260,
            "test path is not past MAX_PATH"
        );

        let out = validate(&f, &roots(&[&base]), Policy::Read).expect("long path must validate");
        assert!(
            out.to_string_lossy().starts_with(r"\\?\"),
            "validated path must stay verbatim, got {out:?}"
        );
        assert!(!display_path(&out).to_string_lossy().starts_with(r"\\?\"));
    }

    #[test]
    fn display_path_strips_verbatim_forms() {
        assert_eq!(
            display_path(Path::new(r"\\?\C:\x\y")),
            PathBuf::from(r"C:\x\y")
        );
        assert_eq!(
            display_path(Path::new(r"\\?\UNC\server\share\f")),
            PathBuf::from(r"\\server\share\f")
        );
    }

    // ----------------------------------------------------------- new files

    #[test]
    fn a_new_file_in_a_root_is_allowed() {
        let r = tmp("newfile");
        let p = validate_new_file(&r, std::ffi::OsStr::new("Resume.pdf"), &roots(&[&r]))
            .expect("delivering into a root must be allowed");
        assert!(p.ends_with("Resume.pdf"));
    }

    #[test]
    fn a_new_file_name_may_not_contain_a_path() {
        let r = tmp("newfile-trav");
        for bad in [r"..\evil.txt", r"sub\evil.txt", r"C:\evil.txt"] {
            assert_eq!(
                validate_new_file(&r, std::ffi::OsStr::new(bad), &roots(&[&r])),
                Err(PathRejection::Traversal),
                "{bad}"
            );
        }
    }

    // ----------------------------------------------------------- known folders

    #[test]
    #[cfg(windows)]
    fn known_folders_resolve_verbatim() {
        let all = crate::known_folders::default_roots();
        assert!(!all.is_empty(), "no known folders resolved");
        for r in &all {
            assert!(
                r.path.to_string_lossy().starts_with(r"\\?\"),
                "root must be stored verbatim: {:?}",
                r.path
            );
        }
    }

    #[test]
    #[cfg(windows)]
    fn desktop_documents_and_downloads_honour_their_policies() {
        let all = crate::known_folders::default_roots();
        for kind in [
            FolderKind::Desktop,
            FolderKind::Documents,
            FolderKind::Downloads,
        ] {
            let Some(root) = all.iter().find(|r| r.kind == Some(kind)) else {
                eprintln!("SKIPPED {kind:?}: not present on this machine");
                continue;
            };
            assert!(
                validate(&root.path, &all, Policy::Read).is_ok(),
                "{kind:?} must be readable"
            );
            assert!(
                validate(&root.path, &all, Policy::WriteInto).is_ok(),
                "{kind:?} must accept a delivery"
            );
            assert_eq!(
                validate(&root.path, &all, Policy::Recycle),
                Err(PathRejection::IsRoot),
                "{kind:?} must not be recyclable as a whole"
            );
        }
    }

    #[test]
    fn defaults_do_not_contain_the_old_scratch_folder() {
        let all = crate::known_folders::default_roots();
        assert!(
            !all.iter()
                .any(|r| r.path.to_string_lossy().to_lowercase().contains("droptest")),
            "the temporary droptest folder must not ship in the defaults"
        );
    }
}

//! Windows Known Folder resolution.
//!
//! Desktop, Documents and Downloads must never be built from `USERPROFILE`.
//! Windows redirects them freely -- OneDrive Backup moves Desktop and Documents
//! into `%USERPROFILE%\OneDrive\Desktop`, Group Policy can point them at a
//! network share, and a user can simply move them to another drive. Only the
//! shell knows where they actually are.
//!
//! Paths come back canonicalised, which on Windows means they keep the `\?\`
//! verbatim prefix. That is deliberate: it is what makes paths longer than
//! MAX_PATH work. Convert to a display form only at a UI boundary.

use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FolderKind {
    Desktop,
    Documents,
    Downloads,
}

impl FolderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            FolderKind::Desktop => "Desktop",
            FolderKind::Documents => "Documents",
            FolderKind::Downloads => "Downloads",
        }
    }

    pub const ALL: [FolderKind; 3] = [
        FolderKind::Desktop,
        FolderKind::Documents,
        FolderKind::Downloads,
    ];
}

/// A resolved, canonical filesystem root the app is allowed to touch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Root {
    pub kind: Option<FolderKind>,
    /// Canonical, verbatim (`\?\`) form. Internal use only.
    pub path: PathBuf,
}

impl Root {
    pub fn custom(path: PathBuf) -> Option<Root> {
        path.canonicalize().ok().map(|p| Root {
            kind: None,
            path: p,
        })
    }

    pub fn label(&self) -> String {
        match self.kind {
            Some(k) => k.as_str().to_string(),
            None => crate::safepath::display_path(&self.path)
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "(root)".into()),
        }
    }
}

#[cfg(target_os = "windows")]
pub fn resolve(kind: FolderKind) -> Option<PathBuf> {
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::Shell::{
        FOLDERID_Desktop, FOLDERID_Documents, FOLDERID_Downloads, SHGetKnownFolderPath,
        KNOWN_FOLDER_FLAG,
    };

    let id = match kind {
        FolderKind::Desktop => FOLDERID_Desktop,
        FolderKind::Documents => FOLDERID_Documents,
        FolderKind::Downloads => FOLDERID_Downloads,
    };

    unsafe {
        let pw = SHGetKnownFolderPath(&id, KNOWN_FOLDER_FLAG(0), None).ok()?;
        // The shell allocates this; we own it from here.
        let s = pw.to_string().ok();
        CoTaskMemFree(Some(pw.0 as *const _));
        // Canonicalise so the stored root is verbatim and reparse-free, which
        // is what every later comparison is done against.
        s.map(PathBuf::from).and_then(|p| p.canonicalize().ok())
    }
}

#[cfg(not(target_os = "windows"))]
pub fn resolve(_kind: FolderKind) -> Option<PathBuf> {
    None
}

/// The roots the app indexes and delivers into by default.
///
/// Deliberately narrow, and deliberately not a scratch directory: an earlier
/// version shipped `C:\dev\digipet\droptest` in here.
pub fn default_roots() -> Vec<Root> {
    FolderKind::ALL
        .iter()
        .filter_map(|&k| {
            resolve(k).map(|path| Root {
                kind: Some(k),
                path,
            })
        })
        .collect()
}

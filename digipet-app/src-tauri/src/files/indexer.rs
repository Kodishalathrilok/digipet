//! Metadata-only filesystem indexer.
//!
//! Records names, sizes and timestamps. It never opens a file: no contents, no
//! PDF parsing, no OCR, no embeddings. Opening files would be slow, would
//! trigger OneDrive to hydrate cloud placeholders, and is not needed to answer
//! "fetch my resume".
//!
//! Runs on its own thread. Nothing here may touch the pet thread, which owns
//! animation, hit-testing and the drop target and must stay responsive.
//!
//! Robustness is the main design constraint. A real Windows tree contains
//! locked files, permission failures, cloud placeholders, junctions pointing
//! anywhere, and files that vanish mid-walk. Any one of those must cost a
//! skip, not a scan.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::db::Db;
use super::models::{now_secs, FileRecord};
use super::status::StatusHandle;

/// Rows per transaction. One transaction per file would fsync per file and
/// make a large tree unbearable; one transaction for everything would hold a
/// write lock for the whole scan.
const BATCH: usize = 500;

/// Directory names never worth walking. Each is either enormous, machine-
/// generated, or actively hostile to indexing.
const SKIP_DIRS: [&str; 8] = [
    "node_modules",
    ".git",
    "target",
    "$RECYCLE.BIN",
    "System Volume Information",
    "AppData",
    ".venv",
    "__pycache__",
];

pub struct Indexer {
    pub db: Arc<Mutex<Db>>,
    pub status: StatusHandle,
    /// Canonical paths never to descend into -- above all, our own database.
    pub excluded: Vec<PathBuf>,
}

impl Indexer {
    pub fn new(db: Arc<Mutex<Db>>, status: StatusHandle) -> Indexer {
        let mut excluded = Vec::new();
        if let Some(d) = crate::known_folders::app_data_dir() {
            excluded.push(d);
        }
        Indexer {
            db,
            status,
            excluded,
        }
    }

    fn is_excluded(&self, p: &Path) -> bool {
        self.excluded.iter().any(|e| p.starts_with(e))
    }

    /// Index every enabled root. Returns the total number of rows written.
    pub fn run(&self) -> Result<u64, String> {
        self.status.begin();
        let roots = {
            let db = self.db.lock().unwrap();
            db.enabled_roots().map_err(|e| e.to_string())?
        };
        self.status.set_roots(roots.len());

        let mut total = 0u64;
        for root in &roots {
            match self.index_root(&root.root_id, &root.resolved_path) {
                Ok(n) => total += n,
                Err(e) => {
                    self.status.error(&format!("root {}: {e}", root.kind));
                }
            }
            if self.status.cancelled() {
                break;
            }
        }
        self.status.finish();
        Ok(total)
    }

    /// Walk one root iteratively.
    ///
    /// Iterative rather than recursive on purpose: a deep or symlink-looped
    /// tree would blow the stack, and this code is specifically required to
    /// survive hostile directory structures.
    pub fn index_root(&self, root_id: &str, root: &Path) -> Result<u64, String> {
        let scan_started = now_secs();
        // Resolve the root once and reuse it. safepath::validate canonicalises
        // per call, which is right for a handful of interactive operations and
        // wrong for thousands of paths. Same containment logic either way.
        let resolved_root = root
            .canonicalize()
            .map_err(|e| format!("cannot resolve root {}: {e}", root.display()))?;
        let bounds = vec![resolved_root.clone()];

        let mut stack: Vec<PathBuf> = vec![resolved_root.clone()];
        let mut pending: Vec<FileRecord> = Vec::with_capacity(BATCH);
        let mut written = 0u64;

        // The root directory itself is a row, so a delivery destination can be
        // referred to by id like anything else.
        if let Ok(md) = std::fs::metadata(&resolved_root) {
            pending.push(FileRecord::from_parts(root_id, &resolved_root, &md));
        }

        while let Some(dir) = stack.pop() {
            if self.status.cancelled() {
                break;
            }
            let entries = match std::fs::read_dir(&dir) {
                Ok(e) => e,
                Err(e) => {
                    // Permission denied, or the directory went away. Expected.
                    self.status.skip();
                    log_skip(&dir, &e.to_string());
                    continue;
                }
            };

            for entry in entries {
                let entry = match entry {
                    Ok(e) => e,
                    Err(_) => {
                        self.status.skip();
                        continue;
                    }
                };
                let path = entry.path();

                // symlink_metadata does not follow the link, so a reparse point
                // can be recognised before it is trusted.
                let link_md = match std::fs::symlink_metadata(&path) {
                    Ok(m) => m,
                    Err(_) => {
                        // Vanished between read_dir and stat. Normal.
                        self.status.skip();
                        continue;
                    }
                };

                if link_md.file_type().is_symlink() {
                    // A junction or symlink is only followed if its target is
                    // still inside this root. Otherwise it is an escape, and
                    // the whole point of the security model is not to take it.
                    match path.canonicalize() {
                        Ok(target) if crate::safepath::contains(&bounds, &target) => {}
                        _ => {
                            self.status.skip();
                            continue;
                        }
                    }
                }

                if self.is_excluded(&path) {
                    self.status.skip();
                    continue;
                }

                let md = match std::fs::metadata(&path) {
                    Ok(m) => m,
                    Err(_) => {
                        // Locked, offline placeholder, or gone. Skip, continue.
                        self.status.skip();
                        continue;
                    }
                };

                if md.is_dir() {
                    self.status.dir_seen();
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    // Record the directory but do not descend into it. The row
                    // matters: `.git` is how a project is detected, and
                    // recording node_modules lets a later step reason about it
                    // without ever walking a hundred thousand files.
                    pending.push(FileRecord::from_parts(root_id, &path, &md));
                    if SKIP_DIRS.iter().any(|s| s.eq_ignore_ascii_case(&name)) {
                        self.status.skip();
                        continue;
                    }
                    stack.push(path);
                } else {
                    self.status.file_seen();
                    pending.push(FileRecord::from_parts(root_id, &path, &md));
                }

                if pending.len() >= BATCH {
                    written += self.flush(&mut pending)?;
                }
            }
        }

        written += self.flush(&mut pending)?;

        // Anything not re-stamped by this scan is no longer on disk.
        if !self.status.cancelled() {
            let db = self.db.lock().unwrap();
            if let Ok(n) = db.purge_stale(root_id, scan_started) {
                if n > 0 {
                    eprintln!("[index] purged {n} vanished entries under {}", root_id);
                }
            }
        }
        Ok(written)
    }

    /// One transaction per batch.
    fn flush(&self, pending: &mut Vec<FileRecord>) -> Result<u64, String> {
        if pending.is_empty() {
            return Ok(0);
        }
        let mut db = self.db.lock().unwrap();
        let tx = db.conn.transaction().map_err(|e| e.to_string())?;
        let mut n = 0u64;
        for rec in pending.iter() {
            // Inline of Db::upsert_file so the whole batch shares one
            // transaction rather than opening one per row.
            let p = rec.resolved_path.to_string_lossy().to_string();
            let existing: Option<String> = tx
                .query_row(
                    "SELECT file_id FROM files WHERE resolved_path = ?1",
                    rusqlite::params![p],
                    |r| r.get(0),
                )
                .ok();
            let res = match existing {
                Some(id) => tx.execute(
                    "UPDATE files SET root_id=?1,name=?2,normalized_name=?3,extension=?4,
                        size=?5,created_at=?6,modified_at=?7,parent_directory=?8,
                        is_directory=?9,indexed_at=?10 WHERE file_id=?11",
                    rusqlite::params![
                        rec.root_id,
                        rec.name,
                        rec.normalized_name,
                        rec.extension,
                        rec.size,
                        rec.created_at,
                        rec.modified_at,
                        rec.parent_directory.to_string_lossy(),
                        rec.is_directory as i64,
                        rec.indexed_at,
                        id
                    ],
                ),
                None => tx.execute(
                    "INSERT INTO files (file_id,root_id,name,normalized_name,resolved_path,
                        extension,size,created_at,modified_at,parent_directory,is_directory,
                        indexed_at,project_id)
                     VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,NULL)",
                    rusqlite::params![
                        rec.file_id,
                        rec.root_id,
                        rec.name,
                        rec.normalized_name,
                        p,
                        rec.extension,
                        rec.size,
                        rec.created_at,
                        rec.modified_at,
                        rec.parent_directory.to_string_lossy(),
                        rec.is_directory as i64,
                        rec.indexed_at
                    ],
                ),
            };
            match res {
                Ok(_) => n += 1,
                Err(e) => {
                    self.status.error(&e.to_string());
                }
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        self.status.indexed(n);
        pending.clear();
        Ok(n)
    }
}

fn log_skip(p: &Path, why: &str) {
    // Display form: a verbatim path in a log is noise.
    eprintln!(
        "[index] skip {} ({why})",
        crate::safepath::display_path(p).display()
    );
}

/// Start indexing on a background thread. Returns immediately.
pub fn spawn(db: Arc<Mutex<Db>>, status: StatusHandle) {
    std::thread::Builder::new()
        .name("digipet-indexer".into())
        .spawn(move || {
            let idx = Indexer::new(db, status.clone());
            match idx.run() {
                Ok(n) => eprintln!("[index] complete, {n} records"),
                Err(e) => {
                    eprintln!("[index] failed: {e}");
                    status.fail(&e);
                }
            }
        })
        .expect("failed to spawn indexer thread");
}

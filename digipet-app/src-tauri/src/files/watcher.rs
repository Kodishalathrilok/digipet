//! Filesystem watcher keeping the index current.
//!
//! Three things drive the design.
//!
//! **Events are untrusted.** A notification carries a path from outside the
//! program. It is canonicalised and re-validated against the configured roots
//! before it can touch the database, exactly like any other path. A junction
//! created inside a root pointing elsewhere must not become an index entry.
//!
//! **Events are noisy.** Saving a file in a real editor produces a burst --
//! write to a temp file, rename over the original, touch the timestamp -- and
//! Windows can report each step separately. Applying every one would mean
//! several database round trips for a single logical save, so events are
//! coalesced per path over a short window.
//!
//! **Only affected paths are touched.** A change never triggers a rescan of
//! the root; it updates or removes exactly the rows involved.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use notify::{Event, EventKind, RecursiveMode, Watcher};

use super::db::Db;
use super::models::FileRecord;

/// How long a path must be quiet before its change is applied.
///
/// 400ms comfortably covers an editor's write/rename/touch burst while still
/// feeling immediate. Long enough to collapse a save, short enough that a file
/// dropped on the desktop is searchable before the user can ask for it.
pub const DEBOUNCE: Duration = Duration::from_millis(400);

/// What we decided a path needs, after coalescing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// Create/modify/rename-to: (re)read metadata and upsert.
    Upsert,
    /// Remove/rename-from: drop the row if present.
    Remove,
}

/// Apply one coalesced change. Pure with respect to the watcher machinery, so
/// tests can drive it directly without waiting on real filesystem events.
///
/// `roots` are already-canonical root paths.
pub fn apply_change(
    db: &Arc<Mutex<Db>>,
    roots: &[PathBuf],
    root_ids: &HashMap<PathBuf, String>,
    change: Change,
    path: &Path,
) -> bool {
    match change {
        Change::Remove => {
            // A removed path cannot be canonicalised -- it is gone. Deleting by
            // the exact stored key is safe regardless: a path outside the roots
            // was never inserted, so the delete matches nothing.
            let db = db.lock().unwrap();
            db.delete_by_path(path).map(|n| n > 0).unwrap_or(false)
        }
        Change::Upsert => {
            // Resolve, then check containment -- never the other way round.
            let Ok(resolved) = path.canonicalize() else {
                return false;
            };
            if !crate::safepath::contains(roots, &resolved) {
                return false;
            }
            let Some(root_id) = roots
                .iter()
                .filter(|r| crate::safepath::contains(std::slice::from_ref(*r), &resolved))
                .max_by_key(|r| r.as_os_str().len())
                .and_then(|r| root_ids.get(r))
            else {
                return false;
            };
            let Ok(md) = std::fs::metadata(&resolved) else {
                return false;
            };
            let rec = FileRecord::from_parts(root_id, &resolved, &md);
            let db = db.lock().unwrap();
            db.upsert_file(&rec).is_ok()
        }
    }
}

/// Classify a notify event into per-path changes.
///
/// A rename arrives either as one event carrying both paths or as a From/To
/// pair. Both collapse to remove-old plus upsert-new: the new row gets a fresh
/// file_id, which is the honest outcome since the old path no longer exists.
/// Preserving the id across a rename would need identity tracking the OS does
/// not reliably give us.
pub fn classify(ev: &Event) -> Vec<(Change, PathBuf)> {
    use notify::event::{ModifyKind, RenameMode};
    let mut out = Vec::new();
    match ev.kind {
        EventKind::Create(_) => {
            for p in &ev.paths {
                out.push((Change::Upsert, p.clone()));
            }
        }
        EventKind::Remove(_) => {
            for p in &ev.paths {
                out.push((Change::Remove, p.clone()));
            }
        }
        EventKind::Modify(ModifyKind::Name(RenameMode::Both)) if ev.paths.len() == 2 => {
            out.push((Change::Remove, ev.paths[0].clone()));
            out.push((Change::Upsert, ev.paths[1].clone()));
        }
        EventKind::Modify(ModifyKind::Name(RenameMode::From)) => {
            for p in &ev.paths {
                out.push((Change::Remove, p.clone()));
            }
        }
        EventKind::Modify(ModifyKind::Name(_)) | EventKind::Modify(_) => {
            // Includes RenameMode::To and plain content/metadata edits. An
            // upsert covers both: if the path exists it is refreshed, and if it
            // does not, canonicalize fails and nothing happens.
            for p in &ev.paths {
                out.push((Change::Upsert, p.clone()));
            }
        }
        _ => {}
    }
    out
}

pub struct FsWatcher {
    _watcher: notify::RecommendedWatcher,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl FsWatcher {
    /// Watch every enabled root recursively. Returns immediately; all work
    /// happens on notify's own thread and one debounce worker.
    pub fn start(db: Arc<Mutex<Db>>) -> Result<FsWatcher, String> {
        let (roots, root_ids) = {
            let d = db.lock().unwrap();
            let rs = d.enabled_roots().map_err(|e| e.to_string())?;
            let mut paths = Vec::new();
            let mut ids = HashMap::new();
            for r in rs {
                if let Ok(c) = r.resolved_path.canonicalize() {
                    ids.insert(c.clone(), r.root_id.clone());
                    paths.push(c);
                }
            }
            (paths, ids)
        };
        if roots.is_empty() {
            return Err("no enabled roots to watch".into());
        }

        let (tx, rx) = mpsc::channel::<Event>();
        let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
            if let Ok(ev) = res {
                // A closed receiver just means we are shutting down.
                let _ = tx.send(ev);
            }
        })
        .map_err(|e| e.to_string())?;

        for r in &roots {
            watcher
                .watch(r, RecursiveMode::Recursive)
                .map_err(|e| format!("watch {}: {e}", r.display()))?;
        }

        let stop = Arc::new(AtomicBool::new(false));
        let stop_w = stop.clone();
        let worker = std::thread::Builder::new()
            .name("digipet-watcher".into())
            .spawn(move || {
                debounce_loop(rx, db, roots, root_ids, stop_w);
            })
            .map_err(|e| e.to_string())?;

        Ok(FsWatcher {
            _watcher: watcher,
            stop,
            worker: Some(worker),
        })
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for FsWatcher {
    fn drop(&mut self) {
        // Dropping the watcher closes the sender, which ends the loop. Joining
        // here means no thread outlives the application.
        self.stop();
    }
}

/// Collect events, coalesce per path, and apply once each path goes quiet.
fn debounce_loop(
    rx: mpsc::Receiver<Event>,
    db: Arc<Mutex<Db>>,
    roots: Vec<PathBuf>,
    root_ids: HashMap<PathBuf, String>,
    stop: Arc<AtomicBool>,
) {
    // path -> (latest intent, when it was last touched)
    let mut pending: HashMap<PathBuf, (Change, Instant)> = HashMap::new();

    loop {
        if stop.load(Ordering::Acquire) {
            break;
        }
        // Wake often enough to flush, but block rather than spin -- this must
        // never become a polling loop.
        match rx.recv_timeout(Duration::from_millis(150)) {
            Ok(ev) => {
                for (change, path) in classify(&ev) {
                    // Last write wins: a create followed by a remove is a
                    // remove, and a rename's two halves land on two paths.
                    pending.insert(path, (change, Instant::now()));
                }
                // Drain anything already queued so a burst is one pass.
                while let Ok(ev) = rx.try_recv() {
                    for (change, path) in classify(&ev) {
                        pending.insert(path, (change, Instant::now()));
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        let now = Instant::now();
        let ready: Vec<PathBuf> = pending
            .iter()
            .filter(|(_, (_, at))| now.duration_since(*at) >= DEBOUNCE)
            .map(|(p, _)| p.clone())
            .collect();
        for p in ready {
            if let Some((change, _)) = pending.remove(&p) {
                apply_change(&db, &roots, &root_ids, change, &p);
            }
        }
    }
}

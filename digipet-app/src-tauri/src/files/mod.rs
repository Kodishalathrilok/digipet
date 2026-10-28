//! Local file intelligence: storage and indexing.
//!
//! Deliberately isolated from `platform/` and `delivery/`. Nothing in here
//! knows about windows, sprites or cat movement, and nothing here runs on the
//! pet thread.

pub mod concept;
#[cfg(test)]
mod concept_tests;
pub mod db;
pub mod indexer;
pub mod models;
pub mod search;
#[cfg(test)]
mod search_tests;
pub mod status;
#[cfg(test)]
mod tests;
pub mod watcher;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use db::Db;
use status::StatusHandle;

/// Where the database lives: the app's own local-appdata folder, never inside
/// Documents/Desktop/Downloads, which are the folders being indexed.
pub fn db_path() -> Option<PathBuf> {
    crate::known_folders::app_data_dir().map(|d| d.join("digipet.db"))
}

/// Open the database and reconcile the roots table with the Known Folders as
/// they resolve *now*. Redirection is handled by keying on the folder kind, so
/// a Desktop that has moved into OneDrive updates its row rather than adding a
/// second one.
pub fn open_and_sync_roots() -> Result<Arc<Mutex<Db>>, String> {
    let path = db_path().ok_or("cannot locate the application data directory")?;
    let db = Db::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;

    for root in crate::known_folders::default_roots() {
        let kind = root
            .kind
            .map(|k| k.as_str().to_string())
            .unwrap_or_else(|| "custom".into());
        if let Err(e) = db.upsert_known_root(&kind, &root.path) {
            eprintln!("[db] failed to record root {kind}: {e}");
        }
    }
    Ok(Arc::new(Mutex::new(db)))
}

/// Kick off a background index, then detect projects and start watching.
///
/// All of it on one background thread: the pet thread must never wait for the
/// filesystem, and the watcher must not start before there is an index for it
/// to keep current.
pub fn start_indexing(
    db: Arc<Mutex<Db>>,
    status: StatusHandle,
) -> Arc<Mutex<Option<watcher::FsWatcher>>> {
    let holder: Arc<Mutex<Option<watcher::FsWatcher>>> = Arc::new(Mutex::new(None));
    let holder_bg = holder.clone();
    std::thread::Builder::new()
        .name("digipet-index-boot".into())
        .spawn(move || {
            let idx = indexer::Indexer::new(db.clone(), status.clone());
            match idx.run() {
                Ok(n) => eprintln!("[index] complete, {n} records"),
                Err(e) => {
                    eprintln!("[index] failed: {e}");
                    status.fail(&e);
                    return;
                }
            }
            match crate::projects::detector::detect(&db.lock().unwrap().conn) {
                Ok(n) => eprintln!("[projects] {n} detected"),
                Err(e) => eprintln!("[projects] detection failed: {e}"),
            }
            match watcher::FsWatcher::start(db) {
                Ok(w) => {
                    eprintln!(
                        "[watch] watching roots (debounce {}ms)",
                        watcher::DEBOUNCE.as_millis()
                    );
                    *holder_bg.lock().unwrap() = Some(w);
                }
                Err(e) => eprintln!("[watch] not started: {e}"),
            }
        })
        .expect("failed to spawn index boot thread");
    holder
}

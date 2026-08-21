//! Local file intelligence: storage and indexing.
//!
//! Deliberately isolated from `platform/` and `delivery/`. Nothing in here
//! knows about windows, sprites or cat movement, and nothing here runs on the
//! pet thread.

pub mod db;

pub mod indexer;
pub mod models;
pub mod status;
#[cfg(test)]
mod tests;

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

/// Kick off a background index. Returns immediately; the pet keeps running.
pub fn start_indexing(db: Arc<Mutex<Db>>, status: StatusHandle) {
    indexer::spawn(db, status);
}

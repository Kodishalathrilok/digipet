//! The benchmark index and its destination directory.
//!
//! Two allowlisted roots, exactly as production has: one the files live in, one
//! they are delivered to. Both are temporary directories created per run, so a
//! benchmark can copy a hundred files without touching anything real.
//!
//! `age_days` is applied to each record's `modified_at` because ranking has a
//! recency term. A corpus where every file has the same timestamp would hide
//! whatever that term does, well or badly.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde::Deserialize;

use crate::delivery::manager::DeliveryManager;
use crate::files::db::Db;
use crate::files::models::{now_secs, FileRecord};
use crate::known_folders::Root;
use crate::testsupport::{scratch, StubOverlay};

#[derive(Debug, Deserialize)]
struct FileSpec {
    name: String,
    age_days: i64,
    /// Subdirectory, relative to the source root. Unused by the shipped
    /// corpus; kept so a fixture can place a file somewhere other than the
    /// root when a test needs two files to share a display name.
    #[serde(default)]
    folder: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FilesDoc {
    files: Vec<FileSpec>,
}

pub struct BenchIndex {
    pub db: Arc<Mutex<Db>>,
    pub delivery: Arc<DeliveryManager>,
    pub source_dir: PathBuf,
    pub dest_dir: PathBuf,
    /// Every indexed file name, for validating that a case's expectation
    /// refers to a file that actually exists.
    pub names: Vec<String>,
}

/// Build the index from `benchmarks/files.json`.
pub fn build(tag: &str) -> BenchIndex {
    let doc: FilesDoc = serde_json::from_str(include_str!("../../benchmarks/files.json"))
        .expect("benchmarks/files.json is not valid JSON");

    let base = scratch(tag);
    let source_dir = base.join("indexed");
    let dest_dir = base.join("delivered");
    std::fs::create_dir_all(&source_dir).unwrap();
    std::fs::create_dir_all(&dest_dir).unwrap();
    let source_dir = source_dir.canonicalize().unwrap();
    let dest_dir = dest_dir.canonicalize().unwrap();

    let db = Arc::new(Mutex::new(Db::open_in_memory().unwrap()));
    let root_id = db
        .lock()
        .unwrap()
        .upsert_known_root("custom", &source_dir)
        .unwrap();

    let now = now_secs();
    let mut names = Vec::new();
    for spec in &doc.files {
        let dir = match &spec.folder {
            Some(f) => {
                let d = source_dir.join(f);
                std::fs::create_dir_all(&d).unwrap();
                d
            }
            None => source_dir.clone(),
        };
        let path = dir.join(&spec.name);
        // Contents are the file's own name, which makes the delivery check
        // meaningful: a copy that lands under the right name but carries the
        // wrong bytes is caught.
        std::fs::write(&path, spec.name.as_bytes()).unwrap();
        let md = std::fs::metadata(&path).unwrap();

        let mut record = FileRecord::from_parts(&root_id, &path, &md);
        record.modified_at = Some(now - spec.age_days * 86_400);
        db.lock().unwrap().upsert_file(&record).unwrap();
        names.push(spec.name.clone());
    }

    // Both directories are roots. The destination has to be one, or
    // `deliver_copy` refuses it -- which is the production rule and is not
    // relaxed here.
    let roots = Arc::new(Mutex::new(vec![
        Root::custom(source_dir.clone()).unwrap(),
        Root::custom(dest_dir.clone()).unwrap(),
    ]));

    let delivery = DeliveryManager::new(db.clone(), StubOverlay::new(), roots);
    delivery.set_destination_override(dest_dir.clone());

    BenchIndex {
        db,
        delivery,
        source_dir,
        dest_dir,
        names,
    }
}

impl BenchIndex {
    /// Index a second file with an existing name, in a subfolder.
    ///
    /// Deliberately not in `files.json`: a duplicate name there makes six
    /// perfectly good retrieval cases ambiguous and drops the benchmark's
    /// delivered count from 68 to 62, which would be measuring this test rather
    /// than the ranking. Only the clarification tests want this condition, so
    /// only they ask for it.
    ///
    /// The condition itself is not contrived. Once DigiPet has delivered
    /// anything, the copy and the original share a display name.
    pub fn add_duplicate(&self, name: &str, folder: &str) {
        let dir = self.source_dir.join(folder);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, name.as_bytes()).unwrap();
        let md = std::fs::metadata(&path).unwrap();
        let root_id = self
            .db
            .lock()
            .unwrap()
            .upsert_known_root("custom", &self.source_dir)
            .unwrap();
        let record = FileRecord::from_parts(&root_id, &path, &md);
        self.db.lock().unwrap().upsert_file(&record).unwrap();
    }

    /// Everything currently sitting in the delivery destination.
    pub fn delivered(&self) -> Vec<String> {
        let mut out: Vec<String> = std::fs::read_dir(&self.dest_dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.file_name().to_string_lossy().to_string())
                    .collect()
            })
            .unwrap_or_default();
        out.sort();
        out
    }

    /// Empty the destination between cases, so each case's delivery is judged
    /// on its own rather than against the accumulated pile.
    pub fn clear_delivered(&self) {
        if let Ok(rd) = std::fs::read_dir(&self.dest_dir) {
            for entry in rd.flatten() {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    /// Does the delivered copy match the source byte for byte, and is it
    /// readable? Fixture contents are the file's own name.
    pub fn delivered_matches(&self, name: &str) -> bool {
        let delivered = self.dest_dir.join(name);
        match (
            std::fs::read(&delivered),
            std::fs::read(self.source_dir.join(name)),
        ) {
            (Ok(a), Ok(b)) => !a.is_empty() && a == b,
            _ => false,
        }
    }

    pub fn cleanup(&self) {
        if let Some(base) = self.source_dir.parent() {
            let _ = std::fs::remove_dir_all(base);
        }
    }
}

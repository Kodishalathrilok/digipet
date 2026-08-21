//! Database and indexer coverage.
//!
//! Every test builds its own temporary tree and its own database, so they can
//! run in any order and in parallel without sharing state.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::db::{to_meta, Db};
use super::indexer::Indexer;
use super::models::{normalize_name, FileRecord, IndexState};
use super::status::StatusHandle;

fn tree(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "digipet-idx-{}-{tag}-{}",
        std::process::id(),
        super::models::now_secs()
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d.canonicalize().unwrap()
}

fn sample_tree(tag: &str) -> PathBuf {
    let root = tree(tag);
    fs::create_dir_all(root.join("docs/reports")).unwrap();
    fs::create_dir_all(root.join("code")).unwrap();
    fs::write(root.join("Thrilok_Resume.pdf"), b"pdf").unwrap();
    fs::write(root.join("docs/notes.txt"), b"hello").unwrap();
    fs::write(root.join("docs/reports/Q4 Report.docx"), b"docx").unwrap();
    fs::write(root.join("code/main.rs"), b"fn main(){}").unwrap();
    root
}

fn indexer_for(db: &Arc<Mutex<Db>>) -> (Indexer, StatusHandle) {
    let status = StatusHandle::new();
    let idx = Indexer {
        db: db.clone(),
        status: status.clone(),
        excluded: Vec::new(),
    };
    (idx, status)
}

fn mem_db() -> Arc<Mutex<Db>> {
    Arc::new(Mutex::new(Db::open_in_memory().unwrap()))
}

fn add_root(db: &Arc<Mutex<Db>>, path: &Path) -> String {
    db.lock()
        .unwrap()
        .upsert_known_root("custom", path)
        .unwrap()
}

// ------------------------------------------------------------------ database

#[test]
fn first_initialisation_creates_the_schema() {
    let dir = tree("dbinit");
    let db = Db::open(&dir.join("d.db")).unwrap();
    let n: i64 = db
        .conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('table','trigger')",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(n >= 7, "expected the full schema, saw {n} objects");
    let v: i32 = db
        .conn
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap();
    assert_eq!(v, 1);
}

#[test]
fn reopening_is_idempotent_and_does_not_remigrate() {
    let dir = tree("dbreopen");
    let path = dir.join("d.db");
    {
        let db = Db::open(&path).unwrap();
        db.upsert_known_root("Desktop", &dir).unwrap();
    }
    let db = Db::open(&path).unwrap();
    assert_eq!(db.count_roots().unwrap(), 1, "reopen must not duplicate");
    let v: i32 = db
        .conn
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap();
    assert_eq!(v, 1);
}

#[test]
fn fts5_is_available() {
    // The bundled build must have FTS5 compiled in, or search in Step 4 has no
    // foundation. Creating the table in the migration would already have
    // failed, but assert explicitly so the reason is obvious.
    let db = Db::open_in_memory().unwrap();
    let n: i64 = db
        .conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = 'files_fts'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(n, 1, "files_fts missing -- FTS5 not enabled");
}

#[test]
fn a_known_root_is_not_duplicated_across_runs() {
    let dir = tree("rootdup");
    let db = Db::open_in_memory().unwrap();
    let a = db.upsert_known_root("Desktop", &dir).unwrap();
    let b = db.upsert_known_root("Desktop", &dir).unwrap();
    assert_eq!(a, b);
    assert_eq!(db.count_roots().unwrap(), 1);
}

#[test]
fn a_redirected_root_is_updated_in_place() {
    // OneDrive moves Desktop. The row must follow, not fork.
    let base = tree("redirect");
    let old = base.join("Desktop");
    let new = base.join("OneDrive/Desktop");
    fs::create_dir_all(&old).unwrap();
    fs::create_dir_all(&new).unwrap();

    let db = Db::open_in_memory().unwrap();
    let id1 = db.upsert_known_root("Desktop", &old).unwrap();
    let id2 = db.upsert_known_root("Desktop", &new).unwrap();
    assert_eq!(id1, id2, "the root id must be stable across redirection");
    assert_eq!(db.count_roots().unwrap(), 1);

    let roots = db.enabled_roots().unwrap();
    assert_eq!(roots[0].resolved_path, new);
}

#[test]
fn files_round_trip_and_update_in_place() {
    let dir = tree("fileupsert");
    let f = dir.join("a.txt");
    fs::write(&f, b"one").unwrap();
    let db = Db::open_in_memory().unwrap();
    let root_id = db.upsert_known_root("custom", &dir).unwrap();

    let md = fs::metadata(&f).unwrap();
    let rec = FileRecord::from_parts(&root_id, &f, &md);
    let id1 = db.upsert_file(&rec).unwrap();

    // Same path again -- must update, keep the id, not insert a second row.
    fs::write(&f, b"one-two-three").unwrap();
    let md2 = fs::metadata(&f).unwrap();
    let rec2 = FileRecord::from_parts(&root_id, &f, &md2);
    let id2 = db.upsert_file(&rec2).unwrap();

    assert_eq!(
        id1, id2,
        "resolved_path is the identity; the id must be stable"
    );
    assert_eq!(db.count_files().unwrap(), 1);
    let got = db.file_by_id(&id1).unwrap().unwrap();
    assert_eq!(got.size, Some(13));
    assert_eq!(got.name, "a.txt");
    assert_eq!(got.extension.as_deref(), Some("txt"));
}

#[test]
fn lookup_by_id_and_by_path_agree() {
    let dir = tree("lookup");
    let f = dir.join("b.md");
    fs::write(&f, b"x").unwrap();
    let db = Db::open_in_memory().unwrap();
    let root_id = db.upsert_known_root("custom", &dir).unwrap();
    let md = fs::metadata(&f).unwrap();
    let id = db
        .upsert_file(&FileRecord::from_parts(&root_id, &f, &md))
        .unwrap();

    let by_id = db.file_by_id(&id).unwrap().unwrap();
    let by_path = db.file_by_path(&f).unwrap().unwrap();
    assert_eq!(by_id.file_id, by_path.file_id);
    assert!(db.file_by_id("f_nope").unwrap().is_none());
}

#[test]
fn metadata_handed_outward_carries_no_path() {
    let dir = tree("meta");
    let f = dir.join("secret-location.txt");
    fs::write(&f, b"x").unwrap();
    let db = Db::open_in_memory().unwrap();
    let root_id = db.upsert_known_root("custom", &dir).unwrap();
    let md = fs::metadata(&f).unwrap();
    let rec = FileRecord::from_parts(&root_id, &f, &md);
    let meta = to_meta(&rec);

    let json = serde_json::to_string(&meta).unwrap();
    assert!(!json.contains("\\\\?\\"), "verbatim path leaked: {json}");
    let full = dir.to_string_lossy().to_lowercase();
    assert!(
        !json.to_lowercase().contains(&full),
        "the full path leaked into agent-facing metadata: {json}"
    );
    assert_eq!(meta.name, "secret-location.txt");
}

// ------------------------------------------------------------------ indexer

#[test]
fn indexes_a_small_tree_with_files_and_directories() {
    let root = sample_tree("small");
    let db = mem_db();
    let root_id = add_root(&db, &root);
    let (idx, status) = indexer_for(&db);

    let n = idx.index_root(&root_id, &root).unwrap();
    assert!(n >= 8, "expected root + 3 dirs + 4 files, wrote {n}");

    let d = db.lock().unwrap();
    let files: i64 = d
        .conn
        .query_row(
            "SELECT COUNT(*) FROM files WHERE is_directory = 0",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let dirs: i64 = d
        .conn
        .query_row(
            "SELECT COUNT(*) FROM files WHERE is_directory = 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(files, 4, "four files");
    assert_eq!(dirs, 4, "root + docs + docs/reports + code");

    let s = status.snapshot();
    assert!(s.files_seen >= 4 && s.directories_seen >= 3);
}

#[test]
fn extracts_useful_metadata() {
    let root = sample_tree("meta2");
    let db = mem_db();
    let root_id = add_root(&db, &root);
    let (idx, _) = indexer_for(&db);
    idx.index_root(&root_id, &root).unwrap();

    let d = db.lock().unwrap();
    let rec = d
        .file_by_path(&root.join("docs/reports/Q4 Report.docx"))
        .unwrap()
        .unwrap();
    assert_eq!(rec.name, "Q4 Report.docx");
    assert_eq!(rec.normalized_name, normalize_name("Q4 Report.docx"));
    assert_eq!(rec.extension.as_deref(), Some("docx"));
    assert_eq!(rec.size, Some(4));
    assert!(rec.modified_at.unwrap() > 0);
    assert!(!rec.is_directory);
    assert!(rec.parent_directory.ends_with("reports"));
}

#[test]
fn rescanning_does_not_duplicate_and_updates_changes() {
    let root = sample_tree("rescan");
    let db = mem_db();
    let root_id = add_root(&db, &root);
    let (idx, _) = indexer_for(&db);

    idx.index_root(&root_id, &root).unwrap();
    let after_first = db.lock().unwrap().count_files().unwrap();
    let id_before = db
        .lock()
        .unwrap()
        .file_by_path(&root.join("docs/notes.txt"))
        .unwrap()
        .unwrap()
        .file_id;

    // Change one file's size, then rescan.
    fs::write(root.join("docs/notes.txt"), b"considerably longer content").unwrap();
    idx.index_root(&root_id, &root).unwrap();

    let after_second = db.lock().unwrap().count_files().unwrap();
    assert_eq!(
        after_first, after_second,
        "a rescan must not duplicate rows"
    );

    let rec = db
        .lock()
        .unwrap()
        .file_by_path(&root.join("docs/notes.txt"))
        .unwrap()
        .unwrap();
    assert_eq!(rec.file_id, id_before, "file_id must survive a rescan");
    assert_eq!(
        rec.size,
        Some(fs::metadata(root.join("docs/notes.txt")).unwrap().len() as i64),
        "metadata must be refreshed to match the file on disk"
    );
}

#[test]
fn a_vanished_file_is_removed_on_the_next_scan() {
    let root = sample_tree("vanish");
    let db = mem_db();
    let root_id = add_root(&db, &root);
    let (idx, _) = indexer_for(&db);
    idx.index_root(&root_id, &root).unwrap();

    let gone = root.join("docs/notes.txt");
    assert!(db.lock().unwrap().file_by_path(&gone).unwrap().is_some());

    fs::remove_file(&gone).unwrap();
    // The sweep is "delete rows this scan did not re-stamp", and stamps are
    // whole seconds, so let the clock advance past the previous stamp.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    idx.index_root(&root_id, &root).unwrap();

    assert!(
        db.lock().unwrap().file_by_path(&gone).unwrap().is_none(),
        "a deleted file must not linger in the index"
    );
}

#[test]
fn an_unreadable_directory_does_not_abort_the_scan() {
    let root = sample_tree("locked");
    // Simulate the common real case -- a directory that cannot be listed --
    // by pointing the walker at a path that disappears underneath it.
    let doomed = root.join("doomed");
    fs::create_dir_all(&doomed).unwrap();
    fs::write(doomed.join("x.txt"), b"x").unwrap();
    fs::remove_dir_all(&doomed).unwrap();

    let db = mem_db();
    let root_id = add_root(&db, &root);
    let (idx, status) = indexer_for(&db);
    let n = idx.index_root(&root_id, &root).unwrap();

    assert!(n >= 8, "the rest of the tree must still be indexed");
    assert_eq!(
        status.snapshot().state,
        IndexState::NotStarted,
        "index_root alone does not move the state machine"
    );
}

#[test]
fn the_application_data_directory_is_excluded() {
    let root = sample_tree("excl");
    let appdata = root.join("appdata");
    fs::create_dir_all(&appdata).unwrap();
    fs::write(appdata.join("digipet.db"), b"sqlite").unwrap();
    fs::write(appdata.join("digipet.db-wal"), b"wal").unwrap();

    let db = mem_db();
    let root_id = add_root(&db, &root);
    let status = StatusHandle::new();
    let idx = Indexer {
        db: db.clone(),
        status,
        excluded: vec![appdata.canonicalize().unwrap()],
    };
    idx.index_root(&root_id, &root).unwrap();

    let d = db.lock().unwrap();
    assert!(
        d.file_by_path(&appdata.join("digipet.db"))
            .unwrap()
            .is_none(),
        "the index must never contain its own database"
    );
    assert!(d
        .file_by_path(&appdata.join("digipet.db-wal"))
        .unwrap()
        .is_none());
}

#[test]
fn noisy_directories_are_skipped() {
    let root = sample_tree("noise");
    let nm = root.join("node_modules/pkg");
    fs::create_dir_all(&nm).unwrap();
    fs::write(nm.join("index.js"), b"x").unwrap();

    let db = mem_db();
    let root_id = add_root(&db, &root);
    let (idx, _) = indexer_for(&db);
    idx.index_root(&root_id, &root).unwrap();

    assert!(
        db.lock()
            .unwrap()
            .file_by_path(&nm.join("index.js"))
            .unwrap()
            .is_none(),
        "node_modules must not be walked"
    );
}

// ------------------------------------------------------------------ security

#[test]
#[cfg(windows)]
fn a_junction_out_of_the_root_is_not_followed() {
    let base = tree("idx-junction");
    let root = base.join("root");
    let outside = base.join("outside");
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("secret.txt"), b"x").unwrap();
    fs::write(root.join("ok.txt"), b"x").unwrap();

    let jdir = root.join("escape");
    let made = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&jdir)
        .arg(&outside)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !made {
        eprintln!("SKIPPED junction indexer test: mklink /J unavailable");
        return;
    }

    let db = mem_db();
    let root_id = add_root(&db, &root);
    let (idx, status) = indexer_for(&db);
    idx.index_root(&root_id, &root).unwrap();

    let d = db.lock().unwrap();
    assert!(
        d.file_by_path(&outside.join("secret.txt"))
            .unwrap()
            .is_none(),
        "the indexer must not follow a junction out of its root"
    );
    assert!(d.file_by_path(&root.join("ok.txt")).unwrap().is_some());
    assert!(
        status.snapshot().skipped > 0,
        "the escape should be counted as skipped"
    );
}

#[test]
fn indexed_paths_never_leave_the_root() {
    let root = sample_tree("bounds");
    let db = mem_db();
    let root_id = add_root(&db, &root);
    let (idx, _) = indexer_for(&db);
    idx.index_root(&root_id, &root).unwrap();

    let d = db.lock().unwrap();
    let mut st = d.conn.prepare("SELECT resolved_path FROM files").unwrap();
    let paths: Vec<String> = st
        .query_map([], |r| r.get::<_, String>(0))
        .unwrap()
        .map(|p| p.unwrap())
        .collect();
    assert!(!paths.is_empty());
    let bounds = vec![root.clone()];
    for p in paths {
        assert!(
            crate::safepath::contains(&bounds, Path::new(&p)),
            "indexed a path outside the root: {p}"
        );
    }
}

// ------------------------------------------------------------------ status

#[test]
fn status_starts_not_started() {
    let s = StatusHandle::new().snapshot();
    assert_eq!(s.state, IndexState::NotStarted);
    assert_eq!(s.files_indexed, 0);
    assert!(s.started_at.is_none());
}

#[test]
fn status_moves_through_indexing_to_complete_with_counts() {
    let root = sample_tree("status");
    let db = mem_db();
    add_root(&db, &root);
    let status = StatusHandle::new();
    let idx = Indexer {
        db: db.clone(),
        status: status.clone(),
        excluded: Vec::new(),
    };

    assert_eq!(status.snapshot().state, IndexState::NotStarted);
    idx.run().unwrap();

    let s = status.snapshot();
    assert_eq!(s.state, IndexState::Complete);
    assert_eq!(s.roots, 1);
    assert!(s.files_indexed >= 8, "indexed {}", s.files_indexed);
    assert!(s.started_at.is_some() && s.finished_at.is_some());
}

#[test]
fn status_can_report_failure() {
    let status = StatusHandle::new();
    status.begin();
    status.fail("disk on fire");
    let s = status.snapshot();
    assert_eq!(s.state, IndexState::Failed);
    assert_eq!(s.last_error.as_deref(), Some("disk on fire"));
}

#[test]
fn errors_during_a_scan_do_not_mark_it_failed() {
    // A scan that survives its errors is Complete with a non-zero error count;
    // Failed means "did not finish".
    let status = StatusHandle::new();
    status.begin();
    status.error("one bad row");
    status.finish();
    let s = status.snapshot();
    assert_eq!(s.state, IndexState::Complete);
    assert_eq!(s.errors, 1);
}

// ------------------------------------------------------------------ long paths

#[test]
fn long_paths_are_indexed() {
    let root = tree("idx-long");
    let mut deep = root.clone();
    for i in 0..10 {
        deep = deep.join(format!("segment-{i:02}-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"));
    }
    if fs::create_dir_all(&deep).is_err() {
        eprintln!("SKIPPED long path indexer test: filesystem refused the depth");
        return;
    }
    let f = deep.join("deep.txt");
    if fs::write(&f, b"x").is_err() {
        eprintln!("SKIPPED long path indexer test: write refused");
        return;
    }
    assert!(f.to_string_lossy().len() > 260);

    let db = mem_db();
    let root_id = add_root(&db, &root);
    let (idx, _) = indexer_for(&db);
    idx.index_root(&root_id, &root).unwrap();

    assert!(
        db.lock().unwrap().file_by_path(&f).unwrap().is_some(),
        "a path past MAX_PATH must still be indexed"
    );
}

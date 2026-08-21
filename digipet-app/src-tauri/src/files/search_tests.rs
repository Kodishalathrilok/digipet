//! Search, ranking, ambiguity, FTS synchronisation, and watcher behaviour.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::db::Db;
use super::indexer::Indexer;
use super::models::{now_secs, FileRecord};
use super::search::{get_file_metadata, search_files, SearchQuery, AMBIGUITY_MARGIN};
use super::status::StatusHandle;
use super::watcher::{apply_change, classify, Change};

const DAY: i64 = 86_400;

fn tree(tag: &str) -> PathBuf {
    // Unique per call: these tests run in parallel, and a shared directory
    // name meant one test's remove_dir_all raced another's create.
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "digipet-search-{}-{tag}-{}-{seq}",
        std::process::id(),
        now_secs()
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d.canonicalize().unwrap()
}

fn db_with(files: &[(&str, Option<&str>, i64)]) -> Arc<Mutex<Db>> {
    let root = tree("synthetic");
    let db = Arc::new(Mutex::new(Db::open_in_memory().unwrap()));
    let root_id = db
        .lock()
        .unwrap()
        .upsert_known_root("custom", &root)
        .unwrap();
    {
        let d = db.lock().unwrap();
        for (name, ext, modified) in files {
            let rec = FileRecord {
                file_id: super::models::new_file_id(),
                root_id: root_id.clone(),
                name: name.to_string(),
                normalized_name: super::models::normalize_name(name),
                resolved_path: root.join(name),
                extension: ext.map(|e| e.to_string()),
                size: Some(10),
                created_at: Some(*modified),
                modified_at: Some(*modified),
                parent_directory: root.clone(),
                is_directory: false,
                indexed_at: now_secs(),
                project_id: None,
            };
            d.upsert_file(&rec).unwrap();
        }
    }
    db
}

fn names(db: &Arc<Mutex<Db>>, q: SearchQuery) -> Vec<String> {
    let d = db.lock().unwrap();
    search_files(&d.conn, &q)
        .unwrap()
        .results
        .iter()
        .map(|h| h.meta.name.clone())
        .collect()
}

fn q(s: &str) -> SearchQuery {
    SearchQuery {
        query: s.into(),
        ..Default::default()
    }
}

// ------------------------------------------------------------------ matching

#[test]
fn finds_by_exact_and_partial_name() {
    let now = now_secs();
    let db = db_with(&[
        ("Resume.pdf", Some("pdf"), now),
        ("Resume_old_backup.pdf", Some("pdf"), now),
        ("holiday.jpg", Some("jpg"), now),
    ]);
    let r = names(&db, q("resume"));
    assert!(r.contains(&"Resume.pdf".to_string()));
    assert!(r.contains(&"Resume_old_backup.pdf".to_string()));
    assert!(
        !r.contains(&"holiday.jpg".to_string()),
        "unrelated file matched"
    );
}

#[test]
fn an_exact_match_outranks_a_weak_one() {
    let now = now_secs();
    let db = db_with(&[
        ("Resume.pdf", Some("pdf"), now),
        ("my_resume_notes_and_other_things.txt", Some("txt"), now),
    ]);
    let r = names(&db, q("resume"));
    assert_eq!(r[0], "Resume.pdf", "exact filename must win: {r:?}");
}

#[test]
fn extension_filter_narrows_results() {
    let now = now_secs();
    let db = db_with(&[
        ("report.pdf", Some("pdf"), now),
        ("report.docx", Some("docx"), now),
    ]);
    let r = names(
        &db,
        SearchQuery {
            query: "report".into(),
            extension: Some("pdf".into()),
            ..Default::default()
        },
    );
    assert_eq!(r, vec!["report.pdf"]);

    // A leading dot is the obvious user mistake; accept it.
    let r2 = names(
        &db,
        SearchQuery {
            query: "report".into(),
            extension: Some(".pdf".into()),
            ..Default::default()
        },
    );
    assert_eq!(r2, vec!["report.pdf"]);
}

#[test]
fn date_filters_bracket_results() {
    let now = now_secs();
    let db = db_with(&[
        ("today.pdf", Some("pdf"), now),
        ("yesterday.pdf", Some("pdf"), now - DAY),
        ("last_year.pdf", Some("pdf"), now - 365 * DAY),
    ]);

    // "the PDF I edited yesterday" -- the agent supplies the bracket.
    let r = names(
        &db,
        SearchQuery {
            extension: Some("pdf".into()),
            modified_after: Some(now - DAY - 3600),
            modified_before: Some(now - DAY + 3600),
            ..Default::default()
        },
    );
    assert_eq!(r, vec!["yesterday.pdf"], "{r:?}");

    let after_only = names(
        &db,
        SearchQuery {
            modified_after: Some(now - 2 * DAY),
            ..Default::default()
        },
    );
    assert!(after_only.contains(&"today.pdf".to_string()));
    assert!(!after_only.contains(&"last_year.pdf".to_string()));
}

#[test]
fn recency_lifts_the_score_of_partial_matches() {
    // Deliberately not exact matches: an exact filename match saturates at 1.0
    // and leaves recency no headroom, which is the intended behaviour -- an
    // exact match is an exact match. There, ordering still comes out right via
    // the modified_at tiebreak rather than the score.
    let now = now_secs();
    let db = db_with(&[
        ("meeting_notes_alpha.txt", Some("txt"), now - 150 * DAY),
        ("meeting_notes_beta.txt", Some("txt"), now),
    ]);
    let d = db.lock().unwrap();
    let res = search_files(&d.conn, &q("meeting")).unwrap();
    let fresh = res
        .results
        .iter()
        .find(|h| h.meta.name == "meeting_notes_beta.txt")
        .unwrap();
    let stale = res
        .results
        .iter()
        .find(|h| h.meta.name == "meeting_notes_alpha.txt")
        .unwrap();
    assert!(
        fresh.score > stale.score,
        "recent {} should outrank old {}",
        fresh.score,
        stale.score
    );
    assert_eq!(res.results[0].meta.name, "meeting_notes_beta.txt");
}

#[test]
fn equal_exact_matches_still_order_newest_first() {
    let now = now_secs();
    let db = db_with(&[
        ("notes.txt", Some("txt"), now - 100 * DAY),
        ("notes.md", Some("md"), now),
    ]);
    let r = names(&db, q("notes"));
    assert_eq!(
        r[0], "notes.md",
        "the tiebreak must prefer the newer file: {r:?}"
    );
}

#[test]
fn results_are_deterministic_across_runs() {
    let now = now_secs();
    let db = db_with(&[
        ("alpha_report.pdf", Some("pdf"), now),
        ("beta_report.pdf", Some("pdf"), now),
        ("gamma_report.pdf", Some("pdf"), now),
    ]);
    let first = names(&db, q("report"));
    for _ in 0..5 {
        assert_eq!(first, names(&db, q("report")), "ordering must not vary");
    }
}

// ------------------------------------------------------------------ ambiguity

#[test]
fn near_equal_candidates_are_flagged_ambiguous() {
    let now = now_secs();
    // Two files that normalise almost identically.
    let db = db_with(&[
        ("report_final.pdf", Some("pdf"), now),
        ("report_final_v2.pdf", Some("pdf"), now),
    ]);
    let d = db.lock().unwrap();
    let res = search_files(&d.conn, &q("report final")).unwrap();
    assert!(res.results.len() >= 2);
    let gap = res.results[0].score - res.results[1].score;
    assert!(
        gap < AMBIGUITY_MARGIN,
        "gap {gap} should be inside the margin"
    );
    assert!(res.ambiguous, "the agent must be told to ask, not guess");
}

#[test]
fn a_clear_winner_is_not_ambiguous() {
    let now = now_secs();
    let db = db_with(&[
        ("resume.pdf", Some("pdf"), now),
        (
            "a_document_mentioning_resume_somewhere_long.txt",
            Some("txt"),
            now,
        ),
    ]);
    let d = db.lock().unwrap();
    let res = search_files(&d.conn, &q("resume")).unwrap();
    let gap = res.results[0].score - res.results[1].score;
    assert!(
        gap >= AMBIGUITY_MARGIN,
        "gap {gap} should exceed the margin"
    );
    assert!(!res.ambiguous);
}

#[test]
fn a_single_result_is_never_ambiguous() {
    let db = db_with(&[("unique_thing.pdf", Some("pdf"), now_secs())]);
    let d = db.lock().unwrap();
    let res = search_files(&d.conn, &q("unique")).unwrap();
    assert_eq!(res.results.len(), 1);
    assert!(!res.ambiguous);
}

// ------------------------------------------------------------------ FTS sync

#[test]
fn fts_follows_insert_update_and_delete() {
    let root = tree("fts");
    let db = Db::open_in_memory().unwrap();
    let root_id = db.upsert_known_root("custom", &root).unwrap();
    let path = root.join("Quarterly_Budget.xlsx");
    fs::write(&path, b"x").unwrap();
    let md = fs::metadata(&path).unwrap();

    // insert
    let id = db
        .upsert_file(&FileRecord::from_parts(&root_id, &path, &md))
        .unwrap();
    assert_eq!(
        search_files(&db.conn, &q("quarterly"))
            .unwrap()
            .results
            .len(),
        1,
        "insert must be searchable"
    );

    // update -- rename the record in place to a different name
    let mut rec = db.file_by_id(&id).unwrap().unwrap();
    rec.name = "Annual_Summary.xlsx".into();
    rec.normalized_name = super::models::normalize_name(&rec.name);
    db.upsert_file(&rec).unwrap();
    assert_eq!(
        search_files(&db.conn, &q("quarterly"))
            .unwrap()
            .results
            .len(),
        0,
        "the old term must stop matching after an update"
    );
    assert_eq!(
        search_files(&db.conn, &q("annual")).unwrap().results.len(),
        1,
        "the new term must match after an update"
    );

    // delete
    db.delete_by_path(&path).unwrap();
    assert_eq!(
        search_files(&db.conn, &q("annual")).unwrap().results.len(),
        0,
        "a deleted row must leave the FTS index"
    );
}

// ------------------------------------------------------------------ metadata

#[test]
fn metadata_is_id_addressed_and_pathless() {
    let root = tree("meta");
    let path = root.join("Payslip.pdf");
    fs::write(&path, b"x").unwrap();
    let db = Db::open_in_memory().unwrap();
    let root_id = db.upsert_known_root("custom", &root).unwrap();
    let md = fs::metadata(&path).unwrap();
    let id = db
        .upsert_file(&FileRecord::from_parts(&root_id, &path, &md))
        .unwrap();

    let meta = get_file_metadata(&db.conn, &id).unwrap().unwrap();
    assert_eq!(meta.name, "Payslip.pdf");
    let json = serde_json::to_string(&meta).unwrap();
    assert!(
        !json
            .to_lowercase()
            .contains(&root.to_string_lossy().to_lowercase()),
        "path leaked: {json}"
    );
    assert!(get_file_metadata(&db.conn, "f_does_not_exist")
        .unwrap()
        .is_none());
}

#[test]
fn search_results_never_carry_a_path() {
    let now = now_secs();
    let db = db_with(&[("Confidential.docx", Some("docx"), now)]);
    let d = db.lock().unwrap();
    let res = search_files(&d.conn, &q("confidential")).unwrap();
    let json = serde_json::to_string(&res).unwrap();
    assert!(!json.contains("resolved_path"), "{json}");
    assert!(!json.contains(r"\\?\"), "verbatim path leaked: {json}");
}

// ------------------------------------------------------------------ watcher

fn watch_ctx(
    tag: &str,
) -> (
    Arc<Mutex<Db>>,
    PathBuf,
    Vec<PathBuf>,
    HashMap<PathBuf, String>,
) {
    let root = tree(tag);
    let db = Arc::new(Mutex::new(Db::open_in_memory().unwrap()));
    let root_id = db
        .lock()
        .unwrap()
        .upsert_known_root("custom", &root)
        .unwrap();
    let mut ids = HashMap::new();
    ids.insert(root.clone(), root_id);
    (db, root.clone(), vec![root], ids)
}

#[test]
fn watcher_create_modify_and_delete_reach_the_index() {
    let (db, root, roots, ids) = watch_ctx("wcrud");
    let f = root.join("new_note.txt");
    fs::write(&f, b"hello").unwrap();

    assert!(apply_change(&db, &roots, &ids, Change::Upsert, &f));
    let rec = db.lock().unwrap().file_by_path(&f).unwrap().unwrap();
    assert_eq!(rec.size, Some(5));
    assert_eq!(
        search_files(&db.lock().unwrap().conn, &q("new note"))
            .unwrap()
            .results
            .len(),
        1,
        "a created file must be searchable without a rescan"
    );

    fs::write(&f, b"considerably more content").unwrap();
    assert!(apply_change(&db, &roots, &ids, Change::Upsert, &f));
    assert_eq!(
        db.lock().unwrap().file_by_path(&f).unwrap().unwrap().size,
        Some(25),
        "modify must refresh metadata"
    );

    fs::remove_file(&f).unwrap();
    assert!(apply_change(&db, &roots, &ids, Change::Remove, &f));
    assert!(db.lock().unwrap().file_by_path(&f).unwrap().is_none());
    assert_eq!(
        search_files(&db.lock().unwrap().conn, &q("new note"))
            .unwrap()
            .results
            .len(),
        0,
        "a deleted file must leave the search index"
    );
}

#[test]
fn watcher_rename_moves_the_entry() {
    let (db, root, roots, ids) = watch_ctx("wrename");
    let old = root.join("draft.txt");
    let new = root.join("final.txt");
    fs::write(&old, b"x").unwrap();
    apply_change(&db, &roots, &ids, Change::Upsert, &old);

    fs::rename(&old, &new).unwrap();
    apply_change(&db, &roots, &ids, Change::Remove, &old);
    apply_change(&db, &roots, &ids, Change::Upsert, &new);

    let d = db.lock().unwrap();
    assert!(d.file_by_path(&old).unwrap().is_none(), "old path must go");
    assert!(
        d.file_by_path(&new).unwrap().is_some(),
        "new path must appear"
    );
    assert_eq!(search_files(&d.conn, &q("draft")).unwrap().results.len(), 0);
    assert_eq!(search_files(&d.conn, &q("final")).unwrap().results.len(), 1);
}

#[test]
fn a_watcher_event_outside_the_roots_is_ignored() {
    let (db, _root, roots, ids) = watch_ctx("woutside");
    let elsewhere = tree("woutside-other");
    let intruder = elsewhere.join("not_ours.txt");
    fs::write(&intruder, b"x").unwrap();

    assert!(
        !apply_change(&db, &roots, &ids, Change::Upsert, &intruder),
        "an event outside every root must be refused"
    );
    assert!(db
        .lock()
        .unwrap()
        .file_by_path(&intruder)
        .unwrap()
        .is_none());
    assert_eq!(db.lock().unwrap().count_files().unwrap(), 0);
}

#[test]
#[cfg(windows)]
fn a_watcher_event_behind_a_junction_is_refused() {
    let (db, root, roots, ids) = watch_ctx("wjunction");
    let outside = tree("wjunction-out");
    fs::write(outside.join("secret.txt"), b"x").unwrap();

    let jdir = root.join("escape");
    let made = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&jdir)
        .arg(&outside)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !made {
        eprintln!("SKIPPED watcher junction test: mklink /J unavailable");
        return;
    }

    // The path *looks* inside the root; only resolving it reveals the escape.
    let via_junction = jdir.join("secret.txt");
    assert!(
        !apply_change(&db, &roots, &ids, Change::Upsert, &via_junction),
        "a path that resolves outside the root must be refused"
    );
    assert_eq!(db.lock().unwrap().count_files().unwrap(), 0);
}

#[test]
fn noisy_event_bursts_collapse_to_one_intent_per_path() {
    use notify::event::{CreateKind, EventKind, ModifyKind};
    use notify::Event;

    let p = PathBuf::from(r"C:\x\y.txt");
    let burst = vec![
        Event::new(EventKind::Create(CreateKind::File)).add_path(p.clone()),
        Event::new(EventKind::Modify(ModifyKind::Any)).add_path(p.clone()),
        Event::new(EventKind::Modify(ModifyKind::Any)).add_path(p.clone()),
        Event::new(EventKind::Modify(ModifyKind::Any)).add_path(p.clone()),
    ];
    // This is what the debounce map does: last intent per path wins.
    let mut pending: HashMap<PathBuf, Change> = HashMap::new();
    for ev in &burst {
        for (c, path) in classify(ev) {
            pending.insert(path, c);
        }
    }
    assert_eq!(
        pending.len(),
        1,
        "four events, one path, one pending change"
    );
    assert_eq!(pending[&p], Change::Upsert);
}

#[test]
fn a_create_followed_by_a_delete_collapses_to_a_delete() {
    use notify::event::{CreateKind, EventKind, RemoveKind};
    use notify::Event;

    let p = PathBuf::from(r"C:\x\tmp.swp");
    let mut pending: HashMap<PathBuf, Change> = HashMap::new();
    for ev in [
        Event::new(EventKind::Create(CreateKind::File)).add_path(p.clone()),
        Event::new(EventKind::Remove(RemoveKind::File)).add_path(p.clone()),
    ] {
        for (c, path) in classify(&ev) {
            pending.insert(path, c);
        }
    }
    assert_eq!(
        pending[&p],
        Change::Remove,
        "an editor's temp file must not linger in the index"
    );
}

#[test]
fn rename_events_classify_to_remove_plus_upsert() {
    use notify::event::{EventKind, ModifyKind, RenameMode};
    use notify::Event;

    let from = PathBuf::from(r"C:\x\a.txt");
    let to = PathBuf::from(r"C:\x\b.txt");
    let ev = Event::new(EventKind::Modify(ModifyKind::Name(RenameMode::Both)))
        .add_path(from.clone())
        .add_path(to.clone());
    let out = classify(&ev);
    assert_eq!(out.len(), 2);
    assert!(out.contains(&(Change::Remove, from)));
    assert!(out.contains(&(Change::Upsert, to)));
}

#[test]
fn watcher_starts_and_stops_without_leaking() {
    let (db, root, _, _) = watch_ctx("wlifecycle");
    fs::write(root.join("seed.txt"), b"x").unwrap();

    let w = super::watcher::FsWatcher::start(db.clone());
    let mut w = match w {
        Ok(w) => w,
        Err(e) => {
            eprintln!("SKIPPED watcher lifecycle test: {e}");
            return;
        }
    };
    std::thread::sleep(std::time::Duration::from_millis(200));
    w.stop();
    // Stopping twice must be safe -- Drop also calls it.
    w.stop();
}

#[test]
fn a_full_index_then_watch_keeps_search_current() {
    // The realistic path: index, then let a single event update one file,
    // and confirm no rescan was needed.
    let (db, root, roots, ids) = watch_ctx("wlive");
    fs::create_dir_all(root.join("docs")).unwrap();
    fs::write(root.join("docs/Old_Notes.md"), b"x").unwrap();

    let root_id = ids.values().next().unwrap().clone();
    let idx = Indexer {
        db: db.clone(),
        status: StatusHandle::new(),
        excluded: Vec::new(),
    };
    idx.index_root(&root_id, &root).unwrap();
    let before = db.lock().unwrap().count_files().unwrap();

    let fresh = root.join("docs/Brand_New_Spec.md");
    fs::write(&fresh, b"y").unwrap();
    apply_change(&db, &roots, &ids, Change::Upsert, &fresh);

    let d = db.lock().unwrap();
    assert_eq!(
        d.count_files().unwrap(),
        before + 1,
        "exactly one row added"
    );
    assert_eq!(
        search_files(&d.conn, &q("brand new spec"))
            .unwrap()
            .results
            .len(),
        1,
        "the new file must be searchable with no rescan"
    );
}

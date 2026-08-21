//! Project detection coverage. Structure only -- no file is ever opened.

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::detector::{classify, detect, search_projects};
use super::models::{ProjectKind, ProjectMeta};
use crate::files::db::Db;
use crate::files::indexer::Indexer;
use crate::files::status::StatusHandle;

fn tree(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "digipet-proj-{}-{tag}-{}",
        std::process::id(),
        crate::files::models::now_secs()
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d.canonicalize().unwrap()
}

/// Build a tree, index it, detect projects, hand back the db.
fn indexed(tag: &str, build: impl Fn(&PathBuf)) -> (Arc<Mutex<Db>>, PathBuf) {
    let root = tree(tag);
    build(&root);
    let db = Arc::new(Mutex::new(Db::open_in_memory().unwrap()));
    let root_id = db
        .lock()
        .unwrap()
        .upsert_known_root("custom", &root)
        .unwrap();
    let idx = Indexer {
        db: db.clone(),
        status: StatusHandle::new(),
        excluded: Vec::new(),
    };
    idx.index_root(&root_id, &root).unwrap();
    detect(&db.lock().unwrap().conn).unwrap();
    (db, root)
}

fn kinds(db: &Arc<Mutex<Db>>) -> Vec<(String, String)> {
    let d = db.lock().unwrap();
    let mut st = d
        .conn
        .prepare("SELECT name, project_type FROM projects ORDER BY name")
        .unwrap();
    let v: Vec<(String, String)> = st
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .map(|x| x.unwrap())
        .collect();
    v
}

// ------------------------------------------------------------ classification

#[test]
fn a_language_marker_beats_git() {
    // Nearly every project has .git, so it must never decide the type.
    assert_eq!(
        classify(&[".git".into(), "cargo.toml".into()]),
        ProjectKind::Rust
    );
    assert_eq!(
        classify(&[".git".into(), "package.json".into()]),
        ProjectKind::Node
    );
    assert_eq!(classify(&[".git".into()]), ProjectKind::Git);
}

#[test]
fn each_ecosystem_is_recognised() {
    assert_eq!(classify(&["cargo.toml".into()]), ProjectKind::Rust);
    assert_eq!(classify(&["pyproject.toml".into()]), ProjectKind::Python);
    assert_eq!(classify(&["requirements.txt".into()]), ProjectKind::Python);
    assert_eq!(classify(&["package.json".into()]), ProjectKind::Node);
    assert_eq!(classify(&["pom.xml".into()]), ProjectKind::Java);
    assert_eq!(classify(&["build.gradle".into()]), ProjectKind::Java);
    assert_eq!(classify(&["go.mod".into()]), ProjectKind::Go);
    assert_eq!(classify(&["app.sln".into()]), ProjectKind::DotNet);
    assert_eq!(classify(&["readme.md".into()]), ProjectKind::Unknown);
}

// ------------------------------------------------------------ detection

#[test]
fn detects_a_node_project_with_git() {
    let (db, _) = indexed("node", |r| {
        fs::create_dir_all(r.join("myapp/src")).unwrap();
        fs::create_dir_all(r.join("myapp/.git")).unwrap();
        fs::write(r.join("myapp/package.json"), b"{}").unwrap();
        fs::write(r.join("myapp/src/index.js"), b"x").unwrap();
    });
    let k = kinds(&db);
    assert_eq!(k.len(), 1, "{k:?}");
    assert_eq!(k[0], ("myapp".to_string(), "node".to_string()));
}

#[test]
fn detects_rust_python_and_java_projects_side_by_side() {
    let (db, _) = indexed("multi", |r| {
        fs::create_dir_all(r.join("rustapp")).unwrap();
        fs::create_dir_all(r.join("rustapp/.git")).unwrap();
        fs::write(r.join("rustapp/Cargo.toml"), b"[package]").unwrap();
        fs::create_dir_all(r.join("pyapp")).unwrap();
        fs::write(r.join("pyapp/pyproject.toml"), b"[tool]").unwrap();
        fs::create_dir_all(r.join("javaapp")).unwrap();
        fs::write(r.join("javaapp/pom.xml"), b"<project/>").unwrap();
    });
    let k = kinds(&db);
    assert_eq!(k.len(), 3, "{k:?}");
    assert!(k.contains(&("rustapp".into(), "rust".into())));
    assert!(k.contains(&("pyapp".into(), "python".into())));
    assert!(k.contains(&("javaapp".into(), "java".into())));
}

#[test]
fn a_directory_with_no_indicator_is_not_a_project() {
    let (db, _) = indexed("plain", |r| {
        fs::create_dir_all(r.join("holiday-photos")).unwrap();
        fs::write(r.join("holiday-photos/a.jpg"), b"x").unwrap();
        fs::write(r.join("holiday-photos/readme.md"), b"x").unwrap();
    });
    assert!(kinds(&db).is_empty(), "{:?}", kinds(&db));
}

#[test]
fn rerunning_detection_does_not_duplicate() {
    let (db, _) = indexed("dupe", |r| {
        fs::create_dir_all(r.join("app")).unwrap();
        fs::write(r.join("app/Cargo.toml"), b"[package]").unwrap();
    });
    let before = kinds(&db).len();
    detect(&db.lock().unwrap().conn).unwrap();
    detect(&db.lock().unwrap().conn).unwrap();
    assert_eq!(kinds(&db).len(), before, "detection must be idempotent");
}

#[test]
fn files_under_a_project_are_tagged_with_it() {
    let (db, root) = indexed("tag", |r| {
        fs::create_dir_all(r.join("app/src")).unwrap();
        fs::write(r.join("app/Cargo.toml"), b"[package]").unwrap();
        fs::write(r.join("app/src/main.rs"), b"fn main(){}").unwrap();
        fs::write(r.join("loose.txt"), b"x").unwrap();
    });
    let d = db.lock().unwrap();
    let inside = d
        .file_by_path(&root.join("app/src/main.rs"))
        .unwrap()
        .unwrap();
    assert!(
        inside.project_id.is_some(),
        "a file in a project must be tagged"
    );
    let outside = d.file_by_path(&root.join("loose.txt")).unwrap().unwrap();
    assert!(
        outside.project_id.is_none(),
        "a file outside every project must not be tagged"
    );
}

// ------------------------------------------------------------ search

#[test]
fn projects_can_be_found_by_name_and_by_type() {
    let (db, _) = indexed("search", |r| {
        fs::create_dir_all(r.join("weatherbot")).unwrap();
        fs::write(r.join("weatherbot/pyproject.toml"), b"[tool]").unwrap();
        fs::create_dir_all(r.join("website")).unwrap();
        fs::write(r.join("website/package.json"), b"{}").unwrap();
    });
    let d = db.lock().unwrap();

    let by_name = search_projects(&d.conn, "weatherbot", 10).unwrap();
    assert_eq!(by_name.len(), 1);
    assert_eq!(by_name[0].name, "weatherbot");

    // "my python project" -- the type carries it, the directory name does not.
    let by_type = search_projects(&d.conn, "python", 10).unwrap();
    assert_eq!(by_type.len(), 1, "{by_type:?}");
    assert_eq!(by_type[0].project_type.as_deref(), Some("python"));
}

#[test]
fn project_search_is_deterministic() {
    let (db, _) = indexed("determ", |r| {
        for n in ["alpha", "beta", "gamma"] {
            fs::create_dir_all(r.join(n)).unwrap();
            fs::write(r.join(n).join("Cargo.toml"), b"[package]").unwrap();
        }
    });
    let d = db.lock().unwrap();
    let a: Vec<String> = search_projects(&d.conn, "rust", 10)
        .unwrap()
        .iter()
        .map(|p| p.project_id.clone())
        .collect();
    for _ in 0..5 {
        let b: Vec<String> = search_projects(&d.conn, "rust", 10)
            .unwrap()
            .iter()
            .map(|p| p.project_id.clone())
            .collect();
        assert_eq!(a, b, "identical queries must return identical order");
    }
}

#[test]
fn agent_facing_project_metadata_carries_no_path() {
    let (db, root) = indexed("nopath", |r| {
        fs::create_dir_all(r.join("secretproj")).unwrap();
        fs::write(r.join("secretproj/go.mod"), b"module x").unwrap();
    });
    let d = db.lock().unwrap();
    let recs = search_projects(&d.conn, "secretproj", 5).unwrap();
    assert_eq!(recs.len(), 1);
    let meta: ProjectMeta = ProjectMeta::from(&recs[0]);
    let json = serde_json::to_string(&meta).unwrap();
    assert!(
        !json
            .to_lowercase()
            .contains(&root.to_string_lossy().to_lowercase()),
        "the project path leaked to the agent surface: {json}"
    );
    assert_eq!(meta.project_type.as_deref(), Some("go"));
    assert!(meta.indicators.contains(&"go.mod".to_string()));
}

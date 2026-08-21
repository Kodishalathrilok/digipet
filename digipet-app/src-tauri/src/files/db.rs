//! SQLite storage.
//!
//! Deliberately knows nothing about Win32 windows, the pet, or delivery
//! mechanics -- it stores rows and answers questions about them.
//!
//! SQLite is compiled into the binary (`rusqlite/bundled`), so there is no
//! runtime to install, no server, and nothing leaves the machine.

use std::path::{Path, PathBuf};

use rusqlite::{params, Connection, OptionalExtension};

use super::models::{new_root_id, now_secs, FileMeta, FileRecord, RootRecord};

pub type DbResult<T> = Result<T, rusqlite::Error>;

/// Bumped whenever the schema changes. `PRAGMA user_version` tracks what the
/// file on disk actually has, so a migration runs once and only once.
const SCHEMA_VERSION: i32 = 1;

pub struct Db {
    pub conn: Connection,
}

impl Db {
    pub fn open(path: &Path) -> DbResult<Db> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let conn = Connection::open(path)?;
        Db::configure(&conn)?;
        let mut db = Db { conn };
        db.migrate()?;
        Ok(db)
    }

    pub fn open_in_memory() -> DbResult<Db> {
        let conn = Connection::open_in_memory()?;
        Db::configure(&conn)?;
        let mut db = Db { conn };
        db.migrate()?;
        Ok(db)
    }

    fn configure(conn: &Connection) -> DbResult<()> {
        // WAL so a long indexing transaction does not block reads from the
        // command thread. NORMAL synchronous is the usual WAL pairing: durable
        // enough for a rebuildable index, and far cheaper than FULL.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        Ok(())
    }

    fn user_version(&self) -> DbResult<i32> {
        self.conn.query_row("PRAGMA user_version", [], |r| r.get(0))
    }

    /// Minimal migration ladder: apply each step whose version is above what
    /// the file already has, in order, inside one transaction. Adding a
    /// migration later means appending an arm, not rewriting this.
    fn migrate(&mut self) -> DbResult<()> {
        let have = self.user_version()?;
        if have >= SCHEMA_VERSION {
            return Ok(());
        }
        let tx = self.conn.transaction()?;
        for v in (have + 1)..=SCHEMA_VERSION {
            match v {
                1 => tx.execute_batch(MIGRATION_1)?,
                _ => unreachable!("no migration defined for version {v}"),
            }
        }
        tx.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        tx.commit()
    }

    // -------------------------------------------------------------- roots

    /// Insert or refresh a known-folder root, keyed on `kind`.
    ///
    /// Keying on kind rather than path is what makes redirection safe: if
    /// OneDrive moves Desktop, the existing row is updated in place instead of
    /// a second Desktop root appearing beside the stale one.
    pub fn upsert_known_root(&self, kind: &str, resolved: &Path) -> DbResult<String> {
        let p = resolved.to_string_lossy().to_string();
        let existing: Option<(String, String)> = self
            .conn
            .query_row(
                "SELECT root_id, resolved_path FROM roots WHERE kind = ?1",
                params![kind],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;

        match existing {
            Some((id, old)) => {
                if old != p {
                    self.conn.execute(
                        "UPDATE roots SET resolved_path = ?1 WHERE root_id = ?2",
                        params![p, id],
                    )?;
                }
                Ok(id)
            }
            None => {
                let id = new_root_id();
                self.conn.execute(
                    "INSERT INTO roots (root_id, kind, resolved_path, enabled, added_at)
                     VALUES (?1, ?2, ?3, 1, ?4)",
                    params![id, kind, p, now_secs()],
                )?;
                Ok(id)
            }
        }
    }

    pub fn enabled_roots(&self) -> DbResult<Vec<RootRecord>> {
        let mut st = self.conn.prepare(
            "SELECT root_id, kind, resolved_path, enabled, added_at
             FROM roots WHERE enabled = 1 ORDER BY kind",
        )?;
        let rows = st.query_map([], |r| {
            Ok(RootRecord {
                root_id: r.get(0)?,
                kind: r.get(1)?,
                resolved_path: PathBuf::from(r.get::<_, String>(2)?),
                enabled: r.get::<_, i64>(3)? != 0,
                added_at: r.get(4)?,
            })
        })?;
        rows.collect()
    }

    pub fn count_roots(&self) -> DbResult<i64> {
        self.conn
            .query_row("SELECT COUNT(*) FROM roots", [], |r| r.get(0))
    }

    // -------------------------------------------------------------- files

    /// Insert, or update in place if this exact path is already known.
    ///
    /// `resolved_path` is the filesystem identity, so a rescan updates rather
    /// than duplicating, and a `file_id` handed out earlier stays valid across
    /// rescans. That matters: a delivery job holds a file_id.
    pub fn upsert_file(&self, rec: &FileRecord) -> DbResult<String> {
        let p = rec.resolved_path.to_string_lossy().to_string();
        let existing: Option<String> = self
            .conn
            .query_row(
                "SELECT file_id FROM files WHERE resolved_path = ?1",
                params![p],
                |r| r.get(0),
            )
            .optional()?;

        if let Some(id) = existing {
            self.conn.execute(
                "UPDATE files SET
                    root_id = ?1, name = ?2, normalized_name = ?3, extension = ?4,
                    size = ?5, created_at = ?6, modified_at = ?7,
                    parent_directory = ?8, is_directory = ?9, indexed_at = ?10
                 WHERE file_id = ?11",
                params![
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
            )?;
            Ok(id)
        } else {
            self.conn.execute(
                "INSERT INTO files (
                    file_id, root_id, name, normalized_name, resolved_path, extension,
                    size, created_at, modified_at, parent_directory, is_directory,
                    indexed_at, project_id)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,NULL)",
                params![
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
            )?;
            Ok(rec.file_id.clone())
        }
    }

    pub fn file_by_id(&self, file_id: &str) -> DbResult<Option<FileRecord>> {
        self.conn
            .query_row(
                "SELECT file_id, root_id, name, normalized_name, resolved_path, extension,
                        size, created_at, modified_at, parent_directory, is_directory,
                        indexed_at, project_id
                 FROM files WHERE file_id = ?1",
                params![file_id],
                row_to_file,
            )
            .optional()
    }

    pub fn file_by_path(&self, path: &Path) -> DbResult<Option<FileRecord>> {
        self.conn
            .query_row(
                "SELECT file_id, root_id, name, normalized_name, resolved_path, extension,
                        size, created_at, modified_at, parent_directory, is_directory,
                        indexed_at, project_id
                 FROM files WHERE resolved_path = ?1",
                params![path.to_string_lossy()],
                row_to_file,
            )
            .optional()
    }

    pub fn count_files(&self) -> DbResult<i64> {
        self.conn
            .query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))
    }

    /// Drop rows for a root that this scan did not touch.
    ///
    /// Sweeping by "older than the scan started" is the simplest correct way
    /// to notice deletions without a second full listing: anything still on
    /// disk was re-stamped during the scan, so whatever is left behind is gone.
    /// Cheap, and self-healing if a previous scan died halfway.
    pub fn purge_stale(&self, root_id: &str, scan_started: i64) -> DbResult<usize> {
        self.conn.execute(
            "DELETE FROM files WHERE root_id = ?1 AND indexed_at < ?2",
            params![root_id, scan_started],
        )
    }

    pub fn delete_by_path(&self, path: &Path) -> DbResult<usize> {
        self.conn.execute(
            "DELETE FROM files WHERE resolved_path = ?1",
            params![path.to_string_lossy()],
        )
    }
}

fn row_to_file(r: &rusqlite::Row) -> rusqlite::Result<FileRecord> {
    Ok(FileRecord {
        file_id: r.get(0)?,
        root_id: r.get(1)?,
        name: r.get(2)?,
        normalized_name: r.get(3)?,
        resolved_path: PathBuf::from(r.get::<_, String>(4)?),
        extension: r.get(5)?,
        size: r.get(6)?,
        created_at: r.get(7)?,
        modified_at: r.get(8)?,
        parent_directory: PathBuf::from(r.get::<_, String>(9)?),
        is_directory: r.get::<_, i64>(10)? != 0,
        indexed_at: r.get(11)?,
        project_id: r.get(12)?,
    })
}

/// Strip the internal path down to what is safe to hand outward.
pub fn to_meta(rec: &FileRecord) -> FileMeta {
    FileMeta {
        file_id: rec.file_id.clone(),
        name: rec.name.clone(),
        extension: rec.extension.clone(),
        size: rec.size,
        created_at: rec.created_at,
        modified_at: rec.modified_at,
        is_directory: rec.is_directory,
        project_id: rec.project_id.clone(),
        parent_display: crate::safepath::display_path(&rec.parent_directory)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
    }
}

const MIGRATION_1: &str = r#"
CREATE TABLE IF NOT EXISTS roots (
    root_id       TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,
    resolved_path TEXT NOT NULL UNIQUE,
    enabled       INTEGER NOT NULL DEFAULT 1,
    added_at      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    project_id     TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    root_directory TEXT NOT NULL UNIQUE,
    project_type   TEXT,
    indicators     TEXT NOT NULL,
    modified_at    INTEGER,
    indexed_at     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    file_id          TEXT PRIMARY KEY,
    root_id          TEXT NOT NULL REFERENCES roots(root_id) ON DELETE CASCADE,
    name             TEXT NOT NULL,
    normalized_name  TEXT NOT NULL,
    resolved_path    TEXT NOT NULL UNIQUE,
    extension        TEXT,
    size             INTEGER,
    created_at       INTEGER,
    modified_at      INTEGER,
    parent_directory TEXT NOT NULL,
    is_directory     INTEGER NOT NULL,
    indexed_at       INTEGER NOT NULL,
    project_id       TEXT REFERENCES projects(project_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_files_norm    ON files(normalized_name);
CREATE INDEX IF NOT EXISTS idx_files_ext_mod ON files(extension, modified_at DESC);
CREATE INDEX IF NOT EXISTS idx_files_parent  ON files(parent_directory);

CREATE TABLE IF NOT EXISTS deliveries (
    delivery_id    TEXT PRIMARY KEY,
    file_id        TEXT NOT NULL REFERENCES files(file_id) ON DELETE CASCADE,
    destination    TEXT NOT NULL,
    operation      TEXT NOT NULL DEFAULT 'COPY',
    status         TEXT NOT NULL,
    delivered_path TEXT,
    error          TEXT,
    created_at     INTEGER NOT NULL,
    updated_at     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS delivery_events (
    id          INTEGER PRIMARY KEY,
    delivery_id TEXT NOT NULL REFERENCES deliveries(delivery_id) ON DELETE CASCADE,
    from_status TEXT,
    to_status   TEXT NOT NULL,
    at          INTEGER NOT NULL
);

-- External-content FTS: the index stores no copy of the text, it points at
-- files.rowid. Triggers keep the two in step. Querying it is Step 4's job;
-- it exists now so the schema does not have to change then.
CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    normalized_name,
    content='files',
    content_rowid='rowid',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS files_ai AFTER INSERT ON files BEGIN
    INSERT INTO files_fts(rowid, normalized_name) VALUES (new.rowid, new.normalized_name);
END;
CREATE TRIGGER IF NOT EXISTS files_ad AFTER DELETE ON files BEGIN
    INSERT INTO files_fts(files_fts, rowid, normalized_name)
        VALUES('delete', old.rowid, old.normalized_name);
END;
CREATE TRIGGER IF NOT EXISTS files_au AFTER UPDATE ON files BEGIN
    INSERT INTO files_fts(files_fts, rowid, normalized_name)
        VALUES('delete', old.rowid, old.normalized_name);
    INSERT INTO files_fts(rowid, normalized_name) VALUES (new.rowid, new.normalized_name);
END;
"#;

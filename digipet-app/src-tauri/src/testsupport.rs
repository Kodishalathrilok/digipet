//! Shared fixtures for the agent and voice tests.
//!
//! `delivery/tests.rs` has its own richer `FakeOverlay` that records every
//! target and portal the manager sets, because those tests are *about*
//! movement. The agent and voice tests are not: they need a delivery manager
//! to exist so the tool router has something to route to, and they never look
//! at where the cat went. This is the smaller thing that satisfies that.
//!
//! Kept separate rather than shared with the delivery tests deliberately --
//! reaching into another module's test fixtures couples two suites that have
//! no reason to move together.

#![cfg(test)]

use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};

use crate::platform::{EventSink, Overlay, PetState, RawWindow, Rect};
use crate::sprites::SpriteBank;

/// An overlay that accepts everything and remembers only the portal, which is
/// the one thing a delivery reads back.
pub struct StubOverlay {
    portal: AtomicI32,
}

impl StubOverlay {
    pub fn new() -> Arc<StubOverlay> {
        Arc::new(StubOverlay {
            portal: AtomicI32::new(i32::MIN),
        })
    }
}

impl Overlay for StubOverlay {
    fn work_area(&self) -> crate::platform::Result<Rect> {
        Ok(Rect {
            x: 0,
            y: 0,
            w: 1920,
            h: 1080,
        })
    }
    fn start(&self, _b: Arc<SpriteBank>, _s: EventSink) -> crate::platform::Result<()> {
        Ok(())
    }
    fn set_state(&self, _s: PetState) -> crate::platform::Result<()> {
        Ok(())
    }

    fn play_clip(&self, _name: &str) -> crate::platform::Result<()> {
        Ok(())
    }
    fn position(&self) -> (i32, i32) {
        (0, 0)
    }
    fn set_visible(&self, _v: bool) -> crate::platform::Result<()> {
        Ok(())
    }
    fn suspend(&self) -> crate::platform::Result<()> {
        Ok(())
    }
    fn resume(&self) -> crate::platform::Result<()> {
        Ok(())
    }
    fn requested_state(&self) -> PetState {
        PetState::Walking
    }
    fn set_move_target(&self, _x: Option<i32>) -> crate::platform::Result<()> {
        Ok(())
    }
    fn set_portal(&self, x: Option<i32>) -> crate::platform::Result<()> {
        self.portal.store(x.unwrap_or(i32::MIN), Ordering::Release);
        Ok(())
    }
    fn portal_position(&self) -> Option<i32> {
        let v = self.portal.load(Ordering::Acquire);
        (v != i32::MIN).then_some(v)
    }
    fn make_visual_click_through(&self, _w: RawWindow) -> crate::platform::Result<()> {
        Ok(())
    }
    fn move_to_trash(&self, _p: &Path) -> crate::platform::Result<()> {
        Ok(())
    }
    fn confirm(&self, _t: &str, _b: &str) -> crate::platform::Result<bool> {
        Ok(true)
    }
    fn foreground_is_fullscreen(&self) -> crate::platform::Result<bool> {
        Ok(false)
    }
}

/// A unique scratch directory. These suites run in parallel, and a shared
/// directory name meant one test's cleanup raced another's setup.
pub fn scratch(tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::AtomicU64;
    static N: AtomicU64 = AtomicU64::new(0);
    let seq = N.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("digipet-{tag}-{}-{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d.canonicalize().unwrap()
}

/// A database, a delivery manager over a stub overlay, and a root that is a
/// temporary directory rather than anywhere a real user keeps files.
pub struct Harness {
    pub db: Arc<Mutex<crate::files::db::Db>>,
    pub delivery: Arc<crate::delivery::manager::DeliveryManager>,
    pub root: std::path::PathBuf,
    pub root_id: String,
}

pub fn harness(tag: &str) -> Harness {
    use crate::files::db::Db;
    use crate::known_folders::Root;

    let root = scratch(tag);
    let db = Arc::new(Mutex::new(Db::open_in_memory().unwrap()));
    let root_id = db
        .lock()
        .unwrap()
        .upsert_known_root("custom", &root)
        .unwrap();
    let roots = Arc::new(Mutex::new(vec![Root::custom(root.clone()).unwrap()]));
    let delivery =
        crate::delivery::manager::DeliveryManager::new(db.clone(), StubOverlay::new(), roots);
    Harness {
        db,
        delivery,
        root,
        root_id,
    }
}

impl Harness {
    /// Index a real file in the scratch root and return its `file_id`.
    pub fn add_file(&self, name: &str, body: &[u8]) -> String {
        use crate::files::models::FileRecord;
        let p = self.root.join(name);
        std::fs::write(&p, body).unwrap();
        let md = std::fs::metadata(&p).unwrap();
        self.db
            .lock()
            .unwrap()
            .upsert_file(&FileRecord::from_parts(&self.root_id, &p, &md))
            .unwrap()
    }

    /// Index something that already exists on disk, anywhere under the root.
    /// Used for files inside subdirectories, where `add_file` would flatten
    /// the layout the project detector needs to see.
    pub fn index_existing(&self, path: &std::path::Path) -> String {
        use crate::files::models::FileRecord;
        let md = std::fs::metadata(path).unwrap();
        self.db
            .lock()
            .unwrap()
            .upsert_file(&FileRecord::from_parts(&self.root_id, path, &md))
            .unwrap()
    }

    pub fn agent(&self) -> Arc<crate::agent::engine::AgentEngine> {
        crate::agent::build_default(self.db.clone(), self.delivery.clone())
    }
}

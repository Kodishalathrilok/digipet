//! Delivery orchestration.
//!
//! Ownership is deliberately narrow. The manager owns delivery state and the
//! filesystem operation; the platform owns position, movement and the portal.
//! They meet at two points only: the manager calls `set_move_target` /
//! `set_portal`, and the platform reports `ReachedTarget` back. Neither keeps
//! a copy of the other's state.
//!
//! The cat never walks to the source file. Most files have no meaningful
//! screen position -- a PDF in Documents is not anywhere -- so a fetch spawns
//! a temporary portal, the cat collects the file there, and the portal
//! disappears when the delivery ends.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use rusqlite::{params, OptionalExtension};

use super::filesystem::{deliver_copy, DeliveryError};
use super::models::{
    DeliveryDestination, DeliveryJob, DeliveryOperation, DeliveryStatus, ResolvedDestination,
};
use crate::files::db::Db;
use crate::files::models::{new_delivery_id, now_secs};
use crate::known_folders::{self, FolderKind, Root};
use crate::platform::Overlay;
use crate::safepath;

/// How long the cat spends visibly picking up and putting down. Short enough
/// not to feel slow, long enough to read as an action rather than a teleport.
const BEAT_MS: u64 = 700;

pub struct DeliveryManager {
    db: Arc<Mutex<Db>>,
    overlay: Arc<dyn Overlay>,
    roots: Arc<Mutex<Vec<Root>>>,
    /// At most one delivery runs at a time -- there is one cat.
    active: Mutex<Option<String>>,
    /// Where DESKTOP resolves to, for tests only.
    ///
    /// The benchmark drives this machine to completion a hundred times, and
    /// every completion copies a real file. Without a seam that means a
    /// hundred files on the developer's actual Desktop, so the alternative to
    /// this field is a benchmark that stops short of the copy and never proves
    /// the thing it exists to prove.
    ///
    /// It replaces a *lookup*, not a check. The resolved directory still goes
    /// through `deliver_copy` and `safepath::validate(Policy::WriteInto)`
    /// against the allowlisted roots, so a benchmark cannot write anywhere the
    /// product could not. Compiled out of every shipped binary.
    #[cfg(test)]
    destination_override: Mutex<Option<PathBuf>>,
}

impl DeliveryManager {
    pub fn new(
        db: Arc<Mutex<Db>>,
        overlay: Arc<dyn Overlay>,
        roots: Arc<Mutex<Vec<Root>>>,
    ) -> Arc<DeliveryManager> {
        Arc::new(DeliveryManager {
            db,
            overlay,
            roots,
            active: Mutex::new(None),
            #[cfg(test)]
            destination_override: Mutex::new(None),
        })
    }

    /// Point DESKTOP at a directory of the caller's choosing. Tests only.
    ///
    /// The directory must still be an allowlisted root, or the copy is refused
    /// exactly as it would be in production.
    #[cfg(test)]
    pub fn set_destination_override(&self, dir: PathBuf) {
        *self.destination_override.lock().unwrap() = Some(dir);
    }

    // ------------------------------------------------------------ geometry

    /// Where the portal sits: near the left edge of the work area, clear of the
    /// bottom-right where the cat delivers and where desktop icons cluster.
    fn portal_x(&self) -> i32 {
        let w = self.overlay.work_area().ok();
        w.map(|w| w.x + (w.w as f32 * 0.12) as i32).unwrap_or(120)
    }

    /// Resolve a destination into "which directory" and "where on screen".
    fn resolve_destination(
        &self,
        dest: &DeliveryDestination,
    ) -> Result<ResolvedDestination, String> {
        if dest.screen() != 0 {
            // Carried through the model, but not yet honoured.
            return Err("only the primary monitor (screen 0) is supported".into());
        }
        #[cfg(test)]
        let desktop = match self.destination_override.lock().unwrap().clone() {
            Some(dir) => dir,
            None => known_folders::resolve(FolderKind::Desktop)
                .ok_or("cannot resolve the Desktop folder")?,
        };
        #[cfg(not(test))]
        let desktop = known_folders::resolve(FolderKind::Desktop)
            .ok_or("cannot resolve the Desktop folder")?;

        let work = self.overlay.work_area().map_err(|e| e.to_string())?;

        let drop_x = match dest {
            // Bottom-right-ish with a margin, rather than dumping at 0,0.
            DeliveryDestination::Desktop => work.x + work.w - (work.w as f32 * 0.18) as i32,
            DeliveryDestination::ScreenPosition { x, .. } => *x,
        };
        Ok(ResolvedDestination {
            dir: desktop,
            drop_x: drop_x.clamp(work.x, work.x + work.w),
        })
    }

    // ------------------------------------------------------------ storage

    fn load(&self, id: &str) -> Option<DeliveryJob> {
        let db = self.db.lock().unwrap();
        db.conn
            .query_row(
                "SELECT delivery_id, file_id, destination, operation, status,
                        delivered_path, error, created_at, updated_at
                 FROM deliveries WHERE delivery_id = ?1",
                params![id],
                |r| {
                    Ok(DeliveryJob {
                        delivery_id: r.get(0)?,
                        file_id: r.get(1)?,
                        destination: serde_json::from_str(&r.get::<_, String>(2)?)
                            .unwrap_or(DeliveryDestination::Desktop),
                        operation: DeliveryOperation::parse(&r.get::<_, String>(3)?)
                            .unwrap_or(DeliveryOperation::Copy),
                        status: DeliveryStatus::parse(&r.get::<_, String>(4)?)
                            .unwrap_or(DeliveryStatus::Failed),
                        delivered_path: r.get(5)?,
                        error: r.get(6)?,
                        created_at: r.get(7)?,
                        updated_at: r.get(8)?,
                    })
                },
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn get(&self, id: &str) -> Option<DeliveryJob> {
        self.load(id)
    }

    /// Apply a guarded transition and append an event. Returns the new job.
    ///
    /// This is the only way status changes; there is no setter. An illegal
    /// jump is refused rather than clamped, because a delivery that skipped
    /// states would copy a file the cat never appeared to fetch.
    pub fn transition(
        &self,
        id: &str,
        to: DeliveryStatus,
        error: Option<String>,
    ) -> Result<DeliveryJob, String> {
        let job = self.load(id).ok_or("unknown delivery")?;
        if !job.status.can_transition_to(to) {
            return Err(format!(
                "illegal transition {} -> {}",
                job.status.as_str(),
                to.as_str()
            ));
        }
        let now = now_secs();
        {
            let db = self.db.lock().unwrap();
            db.conn
                .execute(
                    "UPDATE deliveries SET status = ?1, error = COALESCE(?2, error),
                        updated_at = ?3 WHERE delivery_id = ?4",
                    params![to.as_str(), error, now, id],
                )
                .map_err(|e| e.to_string())?;
            db.conn
                .execute(
                    "INSERT INTO delivery_events (delivery_id, from_status, to_status, at)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![id, job.status.as_str(), to.as_str(), now],
                )
                .map_err(|e| e.to_string())?;
        }
        if to.is_terminal() {
            self.finish_up();
        }
        self.load(id).ok_or_else(|| "delivery vanished".into())
    }

    pub fn events(&self, id: &str) -> Vec<(Option<String>, String, i64)> {
        let db = self.db.lock().unwrap();
        let mut st = match db.conn.prepare(
            "SELECT from_status, to_status, at FROM delivery_events
             WHERE delivery_id = ?1 ORDER BY id",
        ) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let rows = st.query_map(params![id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)));
        rows.map(|r| r.filter_map(|x| x.ok()).collect())
            .unwrap_or_default()
    }

    /// Is a delivery in flight?
    ///
    /// Exists so the app layer can leave the cat's movement alone while one is
    /// running. The manager owns the cat's motion for the length of a delivery
    /// -- it set the move target -- and a status change arriving from somewhere
    /// else must not park the cat halfway to the portal.
    pub fn is_active(&self) -> bool {
        self.active.lock().map(|a| a.is_some()).unwrap_or(false)
    }

    /// Portal down, target cleared, cat back to normal.
    fn finish_up(&self) {
        let _ = self.overlay.set_portal(None);
        let _ = self.overlay.set_move_target(None);
        *self.active.lock().unwrap() = None;
    }

    // ------------------------------------------------------------ lifecycle

    /// Resolve the file, create the job, and leave it at FILE_FOUND.
    ///
    /// Nothing is copied here. The job records an intention.
    pub fn create(
        &self,
        file_id: &str,
        destination: DeliveryDestination,
        operation: DeliveryOperation,
    ) -> Result<DeliveryJob, String> {
        // The id must exist in the index...
        let rec = {
            let db = self.db.lock().unwrap();
            db.file_by_id(file_id)
                .map_err(|e| e.to_string())?
                .ok_or("unknown file_id")?
        };
        // ...and still be a readable file inside a root. A row is not proof.
        let roots = self.roots.lock().unwrap().clone();
        let resolved = safepath::validate(&rec.resolved_path, &roots, safepath::Policy::Read)
            .map_err(|e| format!("source rejected: {e}"))?;
        if resolved.is_dir() {
            return Err("delivering a directory is not supported".into());
        }
        // Fail early rather than after the cat has walked across the screen.
        self.resolve_destination(&destination)?;

        let id = new_delivery_id();
        let now = now_secs();
        {
            let db = self.db.lock().unwrap();
            db.conn
                .execute(
                    "INSERT INTO deliveries (delivery_id, file_id, destination, operation,
                        status, delivered_path, error, created_at, updated_at)
                     VALUES (?1,?2,?3,?4,?5,NULL,NULL,?6,?6)",
                    params![
                        id,
                        file_id,
                        serde_json::to_string(&destination).unwrap_or_default(),
                        operation.as_str(),
                        DeliveryStatus::Created.as_str(),
                        now
                    ],
                )
                .map_err(|e| e.to_string())?;
        }
        self.transition(&id, DeliveryStatus::FileFound, None)
    }

    /// Send the cat to the portal. The FSM advances from `ReachedTarget`.
    pub fn start(&self, id: &str) -> Result<DeliveryJob, String> {
        {
            let mut active = self.active.lock().unwrap();
            if let Some(other) = active.as_ref() {
                if other != id {
                    return Err("another delivery is already running".into());
                }
            }
            *active = Some(id.to_string());
        }
        let px = self.portal_x();
        self.overlay
            .set_portal(Some(px))
            .map_err(|e| e.to_string())?;
        self.overlay
            .set_move_target(Some(px))
            .map_err(|e| e.to_string())?;
        self.transition(id, DeliveryStatus::CatGoingToFile, None)
    }

    /// The cat arrived somewhere. Which leg it just finished is decided by the
    /// delivery's own state, so the platform needs no delivery knowledge.
    pub fn on_reached_target(self: &Arc<Self>) {
        let Some(id) = self.active.lock().unwrap().clone() else {
            return;
        };
        let Some(job) = self.load(&id) else { return };
        match job.status {
            DeliveryStatus::CatGoingToFile => {
                let _ = self.transition(&id, DeliveryStatus::CatPickingUp, None);
                self.beat_then(&id, DeliveryStatus::CatCarrying, {
                    let me = self.clone();
                    let id = id.clone();
                    move || me.begin_carry_leg(&id)
                });
            }
            DeliveryStatus::CatGoingToDestination => {
                let _ = self.transition(&id, DeliveryStatus::CatDropping, None);
                self.beat_then(&id, DeliveryStatus::DeliveringFile, {
                    let me = self.clone();
                    let id = id.clone();
                    move || me.perform_copy(&id)
                });
            }
            _ => {}
        }
    }

    /// Hold a visible beat, advance one state, then run `next`.
    ///
    /// A one-shot sleep on a throwaway thread, not a polling loop, and never
    /// on the pet thread -- the cat keeps animating throughout.
    fn beat_then<F>(&self, id: &str, to: DeliveryStatus, next: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let id = id.to_string();
        let me_db = self.db.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(BEAT_MS));
            // Only continue if the job is still live -- it may have been
            // cancelled during the beat.
            let still_running = {
                let db = me_db.lock().unwrap();
                db.conn
                    .query_row(
                        "SELECT status FROM deliveries WHERE delivery_id = ?1",
                        params![id],
                        |r| r.get::<_, String>(0),
                    )
                    .ok()
                    .and_then(|s| DeliveryStatus::parse(&s))
                    .map(|s| !s.is_terminal())
                    .unwrap_or(false)
            };
            if still_running {
                let _ = to;
                next();
            }
        });
    }

    fn begin_carry_leg(self: Arc<Self>, id: &str) {
        if self
            .transition(id, DeliveryStatus::CatCarrying, None)
            .is_err()
        {
            return;
        }
        let Some(job) = self.load(id) else { return };
        match self.resolve_destination(&job.destination) {
            Ok(d) => {
                let _ = self.overlay.set_move_target(Some(d.drop_x));
                let _ = self.transition(id, DeliveryStatus::CatGoingToDestination, None);
            }
            Err(e) => {
                let _ = self.transition(id, DeliveryStatus::Failed, Some(e));
            }
        }
    }

    /// The only place a file is written.
    fn perform_copy(self: Arc<Self>, id: &str) {
        if self
            .transition(id, DeliveryStatus::DeliveringFile, None)
            .is_err()
        {
            return;
        }
        match self.do_copy(id) {
            Ok(path) => {
                {
                    let db = self.db.lock().unwrap();
                    let _ = db.conn.execute(
                        "UPDATE deliveries SET delivered_path = ?1 WHERE delivery_id = ?2",
                        params![safepath::display_path(&path).display().to_string(), id],
                    );
                }
                let _ = self.transition(id, DeliveryStatus::Delivered, None);
                eprintln!(
                    "[delivery] {id} delivered -> {}",
                    safepath::display_path(&path).display()
                );
            }
            Err(e) => {
                let _ = self.transition(id, DeliveryStatus::Failed, Some(e.to_string()));
                eprintln!("[delivery] {id} failed: {e}");
            }
        }
    }

    fn do_copy(&self, id: &str) -> Result<PathBuf, DeliveryError> {
        let job = self
            .load(id)
            .ok_or_else(|| DeliveryError::Io("delivery vanished".into()))?;
        let rec = {
            let db = self.db.lock().unwrap();
            db.file_by_id(&job.file_id)
                .ok()
                .flatten()
                .ok_or_else(|| DeliveryError::SourceMissing(job.file_id.clone()))?
        };
        let dest = self
            .resolve_destination(&job.destination)
            .map_err(DeliveryError::DestinationRejected)?;
        let roots = self.roots.lock().unwrap().clone();
        deliver_copy(&rec.resolved_path, &dest.dir, &roots)
    }

    /// Run the copy step directly. Used by tests and by any caller driving the
    /// machine manually; it still refuses unless the state is right.
    pub fn complete(self: &Arc<Self>, id: &str) -> Result<DeliveryJob, String> {
        let job = self.load(id).ok_or("unknown delivery")?;
        match job.status {
            DeliveryStatus::CatDropping => {}
            s => return Err(format!("cannot complete from {}", s.as_str())),
        }
        self.clone().perform_copy(id);
        self.load(id).ok_or_else(|| "delivery vanished".into())
    }

    /// Cancel, if there is anything left to cancel.
    ///
    /// A delivery whose copy already succeeded is not retroactively cancelled;
    /// the file is on the desktop and saying otherwise would be a lie.
    pub fn cancel(&self, id: &str) -> Result<DeliveryJob, String> {
        let job = self.load(id).ok_or("unknown delivery")?;
        if job.status.is_terminal() {
            return Err(format!(
                "delivery is already {} and cannot be cancelled",
                job.status.as_str()
            ));
        }
        let out = self.transition(id, DeliveryStatus::Cancelled, Some("cancelled".into()))?;
        self.finish_up();
        Ok(out)
    }
}

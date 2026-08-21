//! digipet spike -- app layer.
//!
//! The pet is rendered by native layered windows, not by the webview. That is
//! a performance decision with a measurement behind it: a full-work-area
//! transparent WebView2 surface idled at ~21% of one core doing nothing but
//! running an empty requestAnimationFrame loop, and the full canvas renderer
//! reached 67%. Preloaded sprites on a small moving layered window removed
//! essentially all of it.
//!
//! Tauri is retained as the application shell -- commands, lifecycle, and a
//! place to put settings UI later -- but it creates no visible window, so no
//! WebView2 compositing happens at all.

mod delivery;
mod files;
mod known_folders;
mod platform;
mod projects;
mod safepath;
mod sprites;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use delivery::manager::DeliveryManager;
use delivery::models::{
    DeliveryDestination, DeliveryJob, DeliveryOperation, DeliveryStatus, FetchOutcome,
};
use files::db::Db;
use files::models::IndexStatus;
use files::search::{SearchQuery, SearchResults};
use files::status::StatusHandle;
use known_folders::Root;
use platform::{Overlay, OverlayEvent, PetState};
use projects::models::ProjectMeta;
use safepath::Policy;
use serde::Serialize;
use sprites::SpriteBank;

pub struct AppState {
    overlay: Arc<dyn Overlay>,
    /// Opened lazily-ish at startup; None only if the app data directory is
    /// unavailable, in which case the pet still runs without file features.
    db: Option<Arc<Mutex<Db>>>,
    index: StatusHandle,
    /// Resolved Known Folder roots. Not paths from the environment: Windows
    /// redirects Desktop/Documents into OneDrive and elsewhere.
    roots: Arc<Mutex<Vec<Root>>>,
    /// Set while a confirmation dialog is up, so a second drop cannot stack a
    /// second modal on top of the first.
    confirming: AtomicBool,
    /// Owns the delivery FSM. None when the index is unavailable.
    delivery: Option<Arc<DeliveryManager>>,
    /// Keeps the watcher alive for the process lifetime; dropped on exit.
    _watcher: Mutex<Option<Arc<Mutex<Option<files::watcher::FsWatcher>>>>>,
}

#[derive(Serialize, Clone)]
struct RecycleReport {
    path: String,
    ok: bool,
    detail: String,
}

// ---------------------------------------------------------------- commands

#[tauri::command]
fn get_work_area(state: tauri::State<'_, Arc<AppState>>) -> Result<platform::Rect, String> {
    state.overlay.work_area().map_err(|e| e.to_string())
}

#[tauri::command]
fn get_allowlist(state: tauri::State<'_, Arc<AppState>>) -> Vec<String> {
    // Display form only: the verbatim prefix is an internal storage detail.
    state
        .roots
        .lock()
        .unwrap()
        .iter()
        .map(|r| {
            format!(
                "{}: {}",
                r.label(),
                safepath::display_path(&r.path).display()
            )
        })
        .collect()
}

/// Progress of the background index. Safe to call at any time; it reads
/// atomics and never blocks the indexer or the pet.
#[tauri::command]
fn index_status(state: tauri::State<'_, Arc<AppState>>) -> IndexStatus {
    state.index.snapshot()
}

/// Structured metadata search. Returns ids and safe metadata -- never a path.
#[tauri::command]
fn search_files(
    state: tauri::State<'_, Arc<AppState>>,
    query: SearchQuery,
) -> Result<SearchResults, String> {
    let db = state.db.as_ref().ok_or("file index unavailable")?;
    let db = db.lock().unwrap();
    files::search::search_files(&db.conn, &query).map_err(|e| e.to_string())
}

/// Project search. Also id-based; the project's directory never leaves Rust.
#[tauri::command]
fn search_projects(
    state: tauri::State<'_, Arc<AppState>>,
    query: String,
    limit: Option<usize>,
) -> Result<Vec<ProjectMeta>, String> {
    let db = state.db.as_ref().ok_or("file index unavailable")?;
    let db = db.lock().unwrap();
    projects::detector::search_projects(&db.conn, &query, limit.unwrap_or(20))
        .map(|v| v.iter().map(ProjectMeta::from).collect())
        .map_err(|e| e.to_string())
}

/// Resolve an id to safe metadata. There is deliberately no path-taking
/// equivalent: the id is the API boundary.
#[tauri::command]
fn get_file_metadata(
    state: tauri::State<'_, Arc<AppState>>,
    file_id: String,
) -> Result<Option<files::models::FileMeta>, String> {
    let db = state.db.as_ref().ok_or("file index unavailable")?;
    let db = db.lock().unwrap();
    files::search::get_file_metadata(&db.conn, &file_id).map_err(|e| e.to_string())
}

fn manager(state: &Arc<AppState>) -> Result<Arc<DeliveryManager>, String> {
    state
        .delivery
        .clone()
        .ok_or_else(|| "delivery unavailable (no file index)".to_string())
}

/// Create a delivery job. Takes a file_id -- never a path.
#[tauri::command]
fn create_delivery_job(
    state: tauri::State<'_, Arc<AppState>>,
    file_id: String,
    destination: DeliveryDestination,
) -> Result<DeliveryJob, String> {
    manager(&state)?.create(&file_id, destination, DeliveryOperation::Copy)
}

#[tauri::command]
fn get_delivery_job(
    state: tauri::State<'_, Arc<AppState>>,
    delivery_id: String,
) -> Result<Option<DeliveryJob>, String> {
    Ok(manager(&state)?.get(&delivery_id))
}

/// Advance the machine by one guarded step. Illegal jumps are refused.
#[tauri::command]
fn update_delivery_state(
    state: tauri::State<'_, Arc<AppState>>,
    delivery_id: String,
    status: String,
) -> Result<DeliveryJob, String> {
    let to = DeliveryStatus::parse(&status).ok_or_else(|| format!("unknown status: {status}"))?;
    manager(&state)?.transition(&delivery_id, to, None)
}

/// Perform the actual copy. Valid only from CAT_DROPPING.
#[tauri::command]
fn complete_delivery(
    state: tauri::State<'_, Arc<AppState>>,
    delivery_id: String,
) -> Result<DeliveryJob, String> {
    manager(&state)?.complete(&delivery_id)
}

#[tauri::command]
fn cancel_delivery(
    state: tauri::State<'_, Arc<AppState>>,
    delivery_id: String,
) -> Result<DeliveryJob, String> {
    manager(&state)?.cancel(&delivery_id)
}

/// Deterministic stand-in for the future agent. No model, no network.
#[tauri::command]
fn mock_fetch_file(
    state: tauri::State<'_, Arc<AppState>>,
    query: String,
) -> Result<FetchOutcome, String> {
    let db = state.db.as_ref().ok_or("file index unavailable")?;
    delivery::mock_agent::fetch(&manager(&state)?, db, &query, DeliveryDestination::Desktop)
}

#[tauri::command]
fn set_state(state: tauri::State<'_, Arc<AppState>>, name: String) -> Result<(), String> {
    let s = match name.as_str() {
        "walking" => PetState::Walking,
        "idle" => PetState::Idle,
        "sleeping" => PetState::Sleeping,
        other => return Err(format!("unknown state: {other}")),
    };
    state.overlay.set_state(s).map_err(|e| e.to_string())
}

/// Validate then confirm then recycle. Validation runs first: prompting about
/// a path we would refuse anyway is worse than saying nothing.
fn confirm_and_recycle(st: &Arc<AppState>, paths: Vec<PathBuf>) -> Vec<RecycleReport> {
    let allow = st.roots.lock().unwrap().clone();
    let mut validated = Vec::new();
    let mut reports = Vec::new();

    for p in &paths {
        match safepath::validate(p, &allow, Policy::Recycle) {
            Ok(resolved) => validated.push(resolved),
            Err(reason) => reports.push(RecycleReport {
                path: p.display().to_string(),
                ok: false,
                detail: format!("rejected: {reason}"),
            }),
        }
    }

    if validated.is_empty() {
        return reports;
    }

    let list = validated
        .iter()
        .map(|p| safepath::display_path(p).display().to_string())
        .collect::<Vec<_>>()
        .join("\n");
    let body = format!(
        "Move {} item(s) to the Recycle Bin?\n\n{list}\n\n\
         This can be undone from the Recycle Bin.",
        validated.len()
    );

    if st.overlay.confirm("digipet", &body).unwrap_or(false) {
        for p in validated {
            let r = st.overlay.move_to_trash(&p);
            reports.push(RecycleReport {
                path: safepath::display_path(&p).display().to_string(),
                ok: r.is_ok(),
                detail: match r {
                    Ok(()) => "moved to Recycle Bin".into(),
                    Err(e) => format!("recycle failed: {e}"),
                },
            });
        }
    } else {
        for p in validated {
            reports.push(RecycleReport {
                path: safepath::display_path(&p).display().to_string(),
                ok: false,
                detail: "cancelled by user".into(),
            });
        }
    }
    reports
}

// ---------------------------------------------------------------- run

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let overlay: Arc<dyn Overlay> =
        Arc::from(platform::backend().expect("no overlay backend for this platform"));

    // Frames live next to the executable in a packaged build, and in the crate
    // during development.
    let frames_dir = locate_frames().expect("could not locate assets/frames");
    let bank =
        Arc::new(SpriteBank::load(&frames_dir).unwrap_or_else(|e| {
            panic!("failed to load sprites from {}: {e}", frames_dir.display())
        }));
    eprintln!(
        "loaded {} frames at {}x{} from {}",
        bank.len(),
        bank.w,
        bank.h,
        frames_dir.display()
    );

    // Resolved via the shell, not USERPROFILE -- log them, because a
    // OneDrive-redirected Desktop is the first thing to check when the app
    // cannot see a file the user swears is there.
    let roots = known_folders::default_roots();
    for r in &roots {
        eprintln!(
            "[roots] {:<10} {}",
            r.label(),
            safepath::display_path(&r.path).display()
        );
    }
    if roots.is_empty() {
        eprintln!("[roots] WARNING: no known folders resolved");
    }

    // Database + index. Failure here must not stop the pet from running, so
    // it degrades to "no file features" rather than aborting startup.
    let index = StatusHandle::new();
    let db = match files::open_and_sync_roots() {
        Ok(db) => {
            if let Some(p) = files::db_path() {
                eprintln!("[db] {}", safepath::display_path(&p).display());
            }
            Some(db)
        }
        Err(e) => {
            eprintln!("[db] unavailable, file features disabled: {e}");
            None
        }
    };

    let watcher_handle = db
        .clone()
        .map(|db| files::start_indexing(db, index.clone()));

    let roots_shared = Arc::new(Mutex::new(roots));
    // Built before AppState because it needs only overlay + db + roots, and
    // AppState needs it.
    let delivery = db
        .clone()
        .map(|db| DeliveryManager::new(db, overlay.clone(), roots_shared.clone()));

    let state = Arc::new(AppState {
        overlay: overlay.clone(),
        db: db.clone(),
        index: index.clone(),
        roots: roots_shared.clone(),
        confirming: AtomicBool::new(false),
        delivery,
        _watcher: Mutex::new(None),
    });

    // Development harness: DIGIPET_MOCK_FETCH="resume" runs the whole mock
    // fetch once the index is ready and narrates it. There is no IPC client in
    // this build to call the command from, and this proves the pipeline before
    // any agent exists. Off unless the variable is set.
    if let (Ok(query), Some(mgr), Some(dbh)) = (
        std::env::var("DIGIPET_MOCK_FETCH"),
        state.delivery.clone(),
        state.db.clone(),
    ) {
        let idx = index.clone();
        let ov = overlay.clone();
        std::thread::spawn(move || {
            // Wait for the initial index rather than racing it.
            for _ in 0..600 {
                if matches!(
                    idx.snapshot().state,
                    files::models::IndexState::Complete | files::models::IndexState::Failed
                ) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            eprintln!("[mock] fetch {query:?}");
            match delivery::mock_agent::fetch(
                &mgr,
                &dbh,
                &query,
                delivery::models::DeliveryDestination::Desktop,
            ) {
                Ok(FetchOutcome::Started { delivery_id, name, .. }) => {
                    eprintln!("[mock] selected {name}, delivery {delivery_id}");
                    let mut last = String::new();
                    for _ in 0..300 {
                        if let Some(j) = mgr.get(&delivery_id) {
                            let now = j.status.as_str().to_string();
                            if now != last {
                                eprintln!(
                                    "[mock] {now}  portal={:?} pet_x={}",
                                    ov.portal_position(),
                                    ov.position().0
                                );
                                last = now;
                            }
                            if j.status.is_terminal() {
                                eprintln!(
                                    "[mock] final={} delivered_path={:?} error={:?}",
                                    j.status.as_str(),
                                    j.delivered_path,
                                    j.error
                                );
                                eprintln!("[mock] portal_after={:?}", ov.portal_position());
                                break;
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
                Ok(other) => eprintln!("[mock] {other:?}"),
                Err(e) => eprintln!("[mock] error: {e}"),
            }
        });
    }

    // Hold the watcher for the process lifetime; dropping it stops the thread.
    *state._watcher.lock().unwrap() = watcher_handle;

    // Indexing runs on its own thread. It must never touch the pet thread,
    // which owns animation, hit-testing and the drop target.

    // Start state, so CPU can be measured per state without a rebuild:
    //   DIGIPET_STATE=walking | idle | sleeping
    let start_state = match std::env::var("DIGIPET_STATE").as_deref() {
        Ok("idle") => PetState::Idle,
        Ok("sleeping") => PetState::Sleeping,
        _ => PetState::Walking,
    };

    let st = state.clone();
    overlay
        .start(
            bank,
            Box::new(move |ev| match ev {
                OverlayEvent::FilesDropped { paths, .. } => {
                    if st.confirming.swap(true, Ordering::SeqCst) {
                        return; // a dialog is already up
                    }
                    let st2 = st.clone();
                    // Off the pet thread: the modal must not block rendering,
                    // and this callback can arrive from inside an OLE drag.
                    std::thread::spawn(move || {
                        for r in confirm_and_recycle(&st2, paths) {
                            eprintln!("[recycle] {} -- {}", r.detail, r.path);
                        }
                        st2.confirming.store(false, Ordering::SeqCst);
                    });
                }
                OverlayEvent::Pressed { .. } => {
                    let _ = st.overlay.set_state(PetState::Idle);
                }
                OverlayEvent::Released => {
                    let _ = st.overlay.set_state(PetState::Walking);
                }
                OverlayEvent::ReachedTarget { .. } => {
                    // The platform reports arrival; only delivery knows what
                    // that arrival meant.
                    if let Some(m) = st.delivery.as_ref() {
                        m.on_reached_target();
                    }
                }
                OverlayEvent::Moved { .. } | OverlayEvent::Hovered => {}
            }),
        )
        .expect("failed to start overlay");

    overlay.set_state(start_state).ok();

    // Fullscreen watchdog. A companion drawing over someone's game is a bug,
    // so stand down entirely rather than merely pausing.
    //
    // The app layer deliberately keeps NO copy of the pet's state. It used to,
    // seeded once at startup and never updated, which meant the pet resumed the
    // startup state after a fullscreen app rather than whatever it was actually
    // doing. suspend()/resume() keep that fact in the platform layer, which is
    // its only owner.
    //
    // This is the one remaining periodic wakeup in the process, at 1.5s -- too
    // coarse to show up in a CPU measurement, fast enough that the pet is gone
    // before it is noticed.
    // Hiding is debounced; coming back is immediate.
    //
    // Windows raises transient full-monitor surfaces during ordinary use --
    // Alt+Tab and Task View are the obvious ones, but the set is open-ended and
    // chasing it by class name is whack-a-mole. A real fullscreen app persists
    // across consecutive samples; a switcher overlay does not. Requiring two in
    // a row costs at most one extra poll before hiding and stops the pet
    // blinking out every time the user changes window.
    const CONSECUTIVE_TO_HIDE: u32 = 2;
    let ov = overlay.clone();
    std::thread::spawn(move || {
        let mut hidden = false;
        let mut streak: u32 = 0;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(1500));
            let fs = ov.foreground_is_fullscreen().unwrap_or(false);
            streak = if fs { streak.saturating_add(1) } else { 0 };

            let want_hidden = if hidden {
                fs // resume the moment it stops looking fullscreen
            } else {
                streak >= CONSECUTIVE_TO_HIDE
            };
            if want_hidden == hidden {
                continue;
            }
            hidden = want_hidden;
            let r = if hidden { ov.suspend() } else { ov.resume() };
            match r {
                Ok(()) => eprintln!(
                    "[overlay] {}",
                    if hidden {
                        "suspended (fullscreen)"
                    } else {
                        "resumed"
                    }
                ),
                Err(e) => eprintln!("[overlay] suspend/resume failed: {e}"),
            }
        }
    });

    // DIGIPET_NO_TAURI=1 skips the Tauri event loop entirely, so its cost can
    // be measured separately from the pet's.
    if std::env::var("DIGIPET_NO_TAURI").as_deref() == Ok("1") {
        eprintln!("running without the Tauri event loop");
        loop {
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }
    }

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            get_work_area,
            get_allowlist,
            index_status,
            search_files,
            search_projects,
            get_file_metadata,
            create_delivery_job,
            get_delivery_job,
            update_delivery_state,
            complete_delivery,
            cancel_delivery,
            mock_fetch_file,
            set_state
        ])
        .build(tauri::generate_context!())
        .expect("error building tauri application")
        .run(|_app, _event| {});
}

/// Frames ship beside the executable; fall back to the source tree in dev.
fn locate_frames() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("assets").join("frames"));
            candidates.push(dir.join("frames"));
        }
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../assets/frames"));
    candidates.into_iter().find(|p| p.is_dir())
}

//! Delivery FSM, filesystem safety, and the mock agent.
//!
//! The FSM and filesystem tests use no windows at all. The few that need an
//! `Overlay` use a fake one that records what it was told, so movement and
//! portal behaviour can be asserted without a display.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};

use super::filesystem::{deliver_copy, unique_name, DeliveryError};
use super::manager::DeliveryManager;
use super::mock_agent;
use super::models::{DeliveryDestination, DeliveryOperation, DeliveryStatus, FetchOutcome};
use crate::files::db::Db;
use crate::files::models::{now_secs, FileRecord};
use crate::known_folders::Root;
use crate::platform::{EventSink, Overlay, PetState, RawWindow, Rect};
use crate::safepath;
use crate::sprites::SpriteBank;

// ------------------------------------------------------------------ fake overlay

/// Records what the delivery manager asked the platform to do.
struct FakeOverlay {
    target: AtomicI32,
    portal: AtomicI32,
    /// Every target ever set, so a whole journey can be asserted.
    targets: Mutex<Vec<Option<i32>>>,
    portals: Mutex<Vec<Option<i32>>>,
}

impl FakeOverlay {
    fn new() -> Arc<FakeOverlay> {
        Arc::new(FakeOverlay {
            target: AtomicI32::new(i32::MIN),
            portal: AtomicI32::new(i32::MIN),
            targets: Mutex::new(Vec::new()),
            portals: Mutex::new(Vec::new()),
        })
    }
}

impl Overlay for FakeOverlay {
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
    fn set_move_target(&self, x: Option<i32>) -> crate::platform::Result<()> {
        self.target.store(x.unwrap_or(i32::MIN), Ordering::Release);
        self.targets.lock().unwrap().push(x);
        Ok(())
    }
    fn set_portal(&self, x: Option<i32>) -> crate::platform::Result<()> {
        self.portal.store(x.unwrap_or(i32::MIN), Ordering::Release);
        self.portals.lock().unwrap().push(x);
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

// ------------------------------------------------------------------ fixtures

fn tree(tag: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = N.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "digipet-deliv-{}-{tag}-{}-{seq}",
        std::process::id(),
        now_secs()
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d.canonicalize().unwrap()
}

struct Ctx {
    db: Arc<Mutex<Db>>,
    mgr: Arc<DeliveryManager>,
    fake: Arc<FakeOverlay>,
    src_dir: PathBuf,
    dest_dir: PathBuf,
    roots: Arc<Mutex<Vec<Root>>>,
}

/// A source root, a destination root, and a manager wired to a fake overlay.
///
/// The destination is a temp directory rather than the real Desktop, so tests
/// never write into the user's actual folders.
fn ctx(tag: &str) -> Ctx {
    let base = tree(tag);
    let src_dir = base.join("src");
    let dest_dir = base.join("dest");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&dest_dir).unwrap();
    let src_dir = src_dir.canonicalize().unwrap();
    let dest_dir = dest_dir.canonicalize().unwrap();

    let db = Arc::new(Mutex::new(Db::open_in_memory().unwrap()));
    db.lock()
        .unwrap()
        .upsert_known_root("custom", &src_dir)
        .unwrap();
    let roots = Arc::new(Mutex::new(vec![
        Root::custom(src_dir.clone()).unwrap(),
        Root::custom(dest_dir.clone()).unwrap(),
    ]));
    let fake = FakeOverlay::new();
    let mgr = DeliveryManager::new(db.clone(), fake.clone(), roots.clone());
    Ctx {
        db,
        mgr,
        fake,
        src_dir,
        dest_dir,
        roots,
    }
}

fn add_file(c: &Ctx, name: &str, body: &[u8]) -> String {
    let p = c.src_dir.join(name);
    fs::write(&p, body).unwrap();
    let md = fs::metadata(&p).unwrap();
    let d = c.db.lock().unwrap();
    let root_id = d.enabled_roots().unwrap()[0].root_id.clone();
    d.upsert_file(&FileRecord::from_parts(&root_id, &p, &md))
        .unwrap()
}

// ------------------------------------------------------------------ FSM

#[test]
fn the_happy_path_is_the_only_forward_route() {
    use DeliveryStatus::*;
    let order = [
        Created,
        FileFound,
        CatGoingToFile,
        CatPickingUp,
        CatCarrying,
        CatGoingToDestination,
        CatDropping,
        DeliveringFile,
        Delivered,
    ];
    for w in order.windows(2) {
        assert!(w[0].can_transition_to(w[1]), "{:?} -> {:?}", w[0], w[1]);
    }
}

#[test]
fn skipping_ahead_is_refused() {
    use DeliveryStatus::*;
    // The dangerous one: jumping straight to the copy would put a file on the
    // desktop that the cat never appeared to fetch.
    assert!(!Created.can_transition_to(DeliveringFile));
    assert!(!FileFound.can_transition_to(Delivered));
    assert!(!CatGoingToFile.can_transition_to(CatCarrying));
    // Backwards is refused too.
    assert!(!CatCarrying.can_transition_to(CatPickingUp));
}

#[test]
fn any_live_state_can_abort_but_terminals_are_final() {
    use DeliveryStatus::*;
    for s in [
        Created,
        FileFound,
        CatGoingToFile,
        CatCarrying,
        DeliveringFile,
    ] {
        assert!(s.can_transition_to(Failed), "{s:?} -> Failed");
        assert!(s.can_transition_to(Cancelled), "{s:?} -> Cancelled");
    }
    for s in [Delivered, Failed, Cancelled] {
        assert!(s.is_terminal());
        assert!(!s.can_transition_to(Failed));
        assert!(!s.can_transition_to(Delivered));
    }
}

#[test]
fn status_strings_round_trip() {
    use DeliveryStatus::*;
    for s in [
        Created,
        FileFound,
        CatGoingToFile,
        CatPickingUp,
        CatCarrying,
        CatGoingToDestination,
        CatDropping,
        DeliveringFile,
        Delivered,
        Failed,
        Cancelled,
    ] {
        assert_eq!(DeliveryStatus::parse(s.as_str()), Some(s));
    }
    assert_eq!(DeliveryStatus::parse("NONSENSE"), None);
}

#[test]
fn every_transition_is_recorded_as_an_event() {
    let c = ctx("events");
    let fid = add_file(&c, "Notes.txt", b"x");
    let job = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap();
    c.mgr
        .transition(&job.delivery_id, DeliveryStatus::CatGoingToFile, None)
        .unwrap();
    c.mgr
        .transition(&job.delivery_id, DeliveryStatus::CatPickingUp, None)
        .unwrap();

    let ev = c.mgr.events(&job.delivery_id);
    let to: Vec<String> = ev.iter().map(|(_, t, _)| t.clone()).collect();
    assert_eq!(
        to,
        vec!["FILE_FOUND", "CAT_GOING_TO_FILE", "CAT_PICKING_UP"]
    );
    assert_eq!(
        ev[1].0.as_deref(),
        Some("FILE_FOUND"),
        "from-status recorded"
    );
}

#[test]
fn an_illegal_transition_is_rejected_and_changes_nothing() {
    let c = ctx("illegal");
    let fid = add_file(&c, "a.txt", b"x");
    let job = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap();
    let before = c.mgr.get(&job.delivery_id).unwrap().status;

    let err = c
        .mgr
        .transition(&job.delivery_id, DeliveryStatus::Delivered, None);
    assert!(err.is_err(), "skipping to Delivered must be refused");
    assert_eq!(c.mgr.get(&job.delivery_id).unwrap().status, before);
}

// ------------------------------------------------------------------ filesystem

#[test]
fn a_copy_leaves_the_original_untouched() {
    let c = ctx("copy");
    let src = c.src_dir.join("Resume.pdf");
    fs::write(&src, b"original bytes").unwrap();
    let roots = c.roots.lock().unwrap().clone();

    let out = deliver_copy(&src, &c.dest_dir, &roots).unwrap();
    assert!(out.exists());
    assert_eq!(fs::read(&out).unwrap(), b"original bytes");
    assert!(src.exists(), "the source must never be moved or deleted");
    assert_eq!(fs::read(&src).unwrap(), b"original bytes");
}

#[test]
fn a_name_collision_never_overwrites() {
    let c = ctx("collide");
    let src = c.src_dir.join("Report.pdf");
    fs::write(&src, b"new").unwrap();
    let existing = c.dest_dir.join("Report.pdf");
    fs::write(&existing, b"PRECIOUS EXISTING DATA").unwrap();
    let roots = c.roots.lock().unwrap().clone();

    let out = deliver_copy(&src, &c.dest_dir, &roots).unwrap();
    assert_eq!(
        out.file_name().unwrap().to_string_lossy(),
        "Report (1).pdf",
        "a collision must be renamed, not overwritten"
    );
    assert_eq!(
        fs::read(&existing).unwrap(),
        b"PRECIOUS EXISTING DATA",
        "the pre-existing file must be untouched"
    );

    let out2 = deliver_copy(&src, &c.dest_dir, &roots).unwrap();
    assert_eq!(
        out2.file_name().unwrap().to_string_lossy(),
        "Report (2).pdf"
    );
}

#[test]
fn collision_naming_keeps_the_extension() {
    let dir = tree("naming");
    fs::write(dir.join("a.tar.gz"), b"x").unwrap();
    let n = unique_name(&dir, "a.tar.gz");
    assert_eq!(n.file_name().unwrap().to_string_lossy(), "a.tar (1).gz");

    fs::write(dir.join("noext"), b"x").unwrap();
    let n2 = unique_name(&dir, "noext");
    assert_eq!(n2.file_name().unwrap().to_string_lossy(), "noext (1)");
}

#[test]
fn no_temporary_file_is_left_behind_after_a_success() {
    let c = ctx("tmp");
    let src = c.src_dir.join("x.txt");
    fs::write(&src, b"x").unwrap();
    let roots = c.roots.lock().unwrap().clone();
    deliver_copy(&src, &c.dest_dir, &roots).unwrap();

    let leftovers: Vec<_> = fs::read_dir(&c.dest_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with(".digipet-"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "atomic copy must not leave a temp file"
    );
}

#[test]
fn a_missing_source_fails_cleanly() {
    let c = ctx("missing");
    let roots = c.roots.lock().unwrap().clone();
    let err = deliver_copy(&c.src_dir.join("ghost.txt"), &c.dest_dir, &roots).unwrap_err();
    assert!(matches!(err, DeliveryError::SourceMissing(_)), "{err}");
}

#[test]
fn a_source_outside_every_root_is_refused() {
    let c = ctx("outsrc");
    let elsewhere = tree("outsrc-other");
    let intruder = elsewhere.join("secret.txt");
    fs::write(&intruder, b"x").unwrap();
    let roots = c.roots.lock().unwrap().clone();

    let err = deliver_copy(&intruder, &c.dest_dir, &roots).unwrap_err();
    assert!(matches!(err, DeliveryError::SourceRejected(_)), "{err}");
}

#[test]
fn a_destination_outside_every_root_is_refused() {
    let c = ctx("outdest");
    let elsewhere = tree("outdest-other");
    let src = c.src_dir.join("a.txt");
    fs::write(&src, b"x").unwrap();
    let roots = c.roots.lock().unwrap().clone();

    let err = deliver_copy(&src, &elsewhere, &roots).unwrap_err();
    assert!(
        matches!(err, DeliveryError::DestinationRejected(_)),
        "{err}"
    );
    assert!(!elsewhere.join("a.txt").exists(), "nothing must be written");
}

#[test]
fn delivering_a_directory_is_refused() {
    let c = ctx("dir");
    let sub = c.src_dir.join("folder");
    fs::create_dir_all(&sub).unwrap();
    let roots = c.roots.lock().unwrap().clone();
    assert!(deliver_copy(&sub, &c.dest_dir, &roots).is_err());
}

#[test]
fn a_long_source_path_still_delivers() {
    let c = ctx("longsrc");
    let mut deep = c.src_dir.clone();
    for i in 0..10 {
        deep = deep.join(format!("segment-{i:02}-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"));
    }
    if fs::create_dir_all(&deep).is_err() {
        eprintln!("SKIPPED long path delivery: filesystem refused the depth");
        return;
    }
    let src = deep.join("Deep_Report.pdf");
    if fs::write(&src, b"x").is_err() {
        eprintln!("SKIPPED long path delivery: write refused");
        return;
    }
    assert!(src.to_string_lossy().len() > 260);
    let roots = c.roots.lock().unwrap().clone();
    let out = deliver_copy(&src, &c.dest_dir, &roots).unwrap();
    assert!(out.exists());
}

// ------------------------------------------------------------------ manager

#[test]
fn creating_a_job_copies_nothing() {
    let c = ctx("nocopy");
    let fid = add_file(&c, "Payslip.pdf", b"x");
    let job = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap();
    assert_eq!(job.status, DeliveryStatus::FileFound);
    assert!(job.delivered_path.is_none());
    let n = fs::read_dir(&c.dest_dir).unwrap().count();
    assert_eq!(n, 0, "creating a job must not touch the filesystem");
}

#[test]
fn an_unknown_file_id_is_refused() {
    let c = ctx("badid");
    assert!(c
        .mgr
        .create(
            "f_nope",
            DeliveryDestination::Desktop,
            DeliveryOperation::Copy
        )
        .is_err());
}

#[test]
fn a_source_that_moved_away_is_refused_at_create_time() {
    let c = ctx("moved");
    let fid = add_file(&c, "Gone.txt", b"x");
    fs::remove_file(c.src_dir.join("Gone.txt")).unwrap();
    // The row still exists; the file does not. A database row is not proof.
    let err = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap_err();
    assert!(err.contains("source rejected"), "{err}");
}

#[test]
fn starting_a_delivery_raises_the_portal_and_aims_the_cat_at_it() {
    let c = ctx("portal");
    let fid = add_file(&c, "Doc.txt", b"x");
    let job = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap();

    assert!(
        c.fake.portal_position().is_none(),
        "no portal before a delivery"
    );
    c.mgr.start(&job.delivery_id).unwrap();

    let portal = c.fake.portal_position().expect("portal must appear");
    let target = c.fake.target.load(Ordering::Acquire);
    assert_eq!(target, portal, "the cat must be sent to the portal");
    assert_eq!(
        c.mgr.get(&job.delivery_id).unwrap().status,
        DeliveryStatus::CatGoingToFile
    );
}

#[test]
fn a_terminal_delivery_lowers_the_portal() {
    let c = ctx("portaldown");
    let fid = add_file(&c, "Doc.txt", b"x");
    let job = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap();
    c.mgr.start(&job.delivery_id).unwrap();
    assert!(c.fake.portal_position().is_some());

    c.mgr.cancel(&job.delivery_id).unwrap();
    assert!(
        c.fake.portal_position().is_none(),
        "the portal must not outlive the delivery"
    );
    assert_eq!(
        c.fake.target.load(Ordering::Acquire),
        i32::MIN,
        "the cat must be released back to normal behaviour"
    );
}

#[test]
fn cancelling_mid_flight_leaves_the_filesystem_alone() {
    let c = ctx("cancel");
    let fid = add_file(&c, "Doc.txt", b"payload");
    let job = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap();
    c.mgr.start(&job.delivery_id).unwrap();
    c.mgr
        .transition(&job.delivery_id, DeliveryStatus::CatPickingUp, None)
        .unwrap();

    let out = c.mgr.cancel(&job.delivery_id).unwrap();
    assert_eq!(out.status, DeliveryStatus::Cancelled);
    assert!(c.src_dir.join("Doc.txt").exists(), "source must survive");
    assert_eq!(fs::read_dir(&c.dest_dir).unwrap().count(), 0);
}

#[test]
fn a_delivered_job_cannot_be_retroactively_cancelled() {
    let c = ctx("nocancel");
    let fid = add_file(&c, "Doc.txt", b"x");
    let job = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap();
    for s in [
        DeliveryStatus::CatGoingToFile,
        DeliveryStatus::CatPickingUp,
        DeliveryStatus::CatCarrying,
        DeliveryStatus::CatGoingToDestination,
        DeliveryStatus::CatDropping,
        DeliveryStatus::DeliveringFile,
        DeliveryStatus::Delivered,
    ] {
        c.mgr.transition(&job.delivery_id, s, None).unwrap();
    }
    let err = c.mgr.cancel(&job.delivery_id).unwrap_err();
    assert!(err.contains("already DELIVERED"), "{err}");
}

#[test]
fn complete_is_refused_from_the_wrong_state() {
    let c = ctx("wrongstate");
    let fid = add_file(&c, "Doc.txt", b"x");
    let job = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap();
    let err = c.mgr.complete(&job.delivery_id).unwrap_err();
    assert!(err.contains("cannot complete from FILE_FOUND"), "{err}");
    assert_eq!(fs::read_dir(&c.dest_dir).unwrap().count(), 0);
}

// ------------------------------------------------------------------ security

#[test]
fn the_destination_model_admits_no_filesystem_path() {
    // A structural check on the API shape: the only destinations expressible
    // are DESKTOP and SCREEN_POSITION. There is no variant carrying a path, so
    // "copy C:\\whatever\\secret.txt to C:\\elsewhere" is not a request that
    // can be formed.
    let as_json = serde_json::to_string(&DeliveryDestination::Desktop).unwrap();
    assert_eq!(as_json, r#"{"type":"DESKTOP"}"#);

    let parsed: Result<DeliveryDestination, _> =
        serde_json::from_str(r#"{"type":"PATH","path":"C:\\Windows\\System32"}"#);
    assert!(parsed.is_err(), "a path destination must not deserialise");
}

#[test]
fn a_non_primary_screen_is_refused_rather_than_silently_ignored() {
    let c = ctx("screen");
    let fid = add_file(&c, "Doc.txt", b"x");
    let err = c
        .mgr
        .create(
            &fid,
            DeliveryDestination::ScreenPosition {
                screen: 1,
                x: 10,
                y: 10,
            },
            DeliveryOperation::Copy,
        )
        .unwrap_err();
    assert!(err.contains("primary monitor"), "{err}");
}

#[test]
fn a_job_payload_carries_no_source_path() {
    let c = ctx("nopath");
    let fid = add_file(&c, "Confidential.pdf", b"x");
    let job = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap();
    let json = serde_json::to_string(&job).unwrap();
    assert!(
        !json
            .to_lowercase()
            .contains(&c.src_dir.to_string_lossy().to_lowercase()),
        "the source path leaked into the job payload: {json}"
    );
    assert!(
        json.contains(&fid),
        "the job should reference the file by id"
    );
}

// ------------------------------------------------------------------ mock agent

#[test]
fn the_mock_agent_delivers_an_unambiguous_match() {
    let c = ctx("agent");
    add_file(&c, "DigiPet_Test_Resume.txt", b"resume bytes");
    add_file(&c, "holiday_photo.jpg", b"x");

    let out = mock_agent::fetch(
        &c.mgr,
        &c.db,
        "digipet test resume",
        DeliveryDestination::Desktop,
    )
    .unwrap();
    match out {
        FetchOutcome::Started {
            name, delivery_id, ..
        } => {
            assert_eq!(name, "DigiPet_Test_Resume.txt");
            assert_eq!(
                c.mgr.get(&delivery_id).unwrap().status,
                DeliveryStatus::CatGoingToFile
            );
            assert!(c.fake.portal_position().is_some(), "portal should be up");
        }
        other => panic!("expected a started delivery, got {other:?}"),
    }
}

#[test]
fn the_mock_agent_refuses_to_guess_between_near_equal_files() {
    let c = ctx("ambig");
    add_file(&c, "report_final.pdf", b"x");
    add_file(&c, "report_final_v2.pdf", b"x");

    let out =
        mock_agent::fetch(&c.mgr, &c.db, "report final", DeliveryDestination::Desktop).unwrap();
    match out {
        FetchOutcome::NeedsClarification { candidates } => {
            assert!(candidates.len() >= 2);
        }
        other => panic!("a near-tie must not be silently resolved, got {other:?}"),
    }
    // Nothing may have started.
    assert!(
        c.fake.portal_position().is_none(),
        "no portal without a decision"
    );
    assert_eq!(fs::read_dir(&c.dest_dir).unwrap().count(), 0);
}

#[test]
fn the_mock_agent_reports_not_found() {
    let c = ctx("notfound");
    add_file(&c, "unrelated.txt", b"x");
    let out = mock_agent::fetch(
        &c.mgr,
        &c.db,
        "zzzznothinglikethis",
        DeliveryDestination::Desktop,
    )
    .unwrap();
    assert!(matches!(out, FetchOutcome::NotFound), "{out:?}");
}

// ------------------------------------------------------------------ end to end

#[test]
fn a_full_delivery_writes_the_file_exactly_once_and_at_the_right_moment() {
    let c = ctx("e2e");
    let fid = add_file(&c, "DigiPet_Test_Resume.txt", b"the payload");
    let job = c
        .mgr
        .create(&fid, DeliveryDestination::Desktop, DeliveryOperation::Copy)
        .unwrap();
    let id = job.delivery_id.clone();
    c.mgr.start(&id).unwrap();

    // Walk the machine by hand, asserting nothing is written until the copy
    // state -- the property the whole design exists to guarantee.
    for s in [
        DeliveryStatus::CatPickingUp,
        DeliveryStatus::CatCarrying,
        DeliveryStatus::CatGoingToDestination,
        DeliveryStatus::CatDropping,
    ] {
        c.mgr.transition(&id, s, None).unwrap();
        assert_eq!(
            fs::read_dir(&c.dest_dir).unwrap().count(),
            0,
            "nothing may be written before DELIVERING_FILE (at {})",
            s.as_str()
        );
    }

    // The real copy needs a real destination; the manager resolves Desktop, so
    // drive the filesystem step directly against the test destination.
    let roots = c.roots.lock().unwrap().clone();
    let src =
        c.db.lock()
            .unwrap()
            .file_by_id(&fid)
            .unwrap()
            .unwrap()
            .resolved_path;
    c.mgr
        .transition(&id, DeliveryStatus::DeliveringFile, None)
        .unwrap();
    let out = deliver_copy(&src, &c.dest_dir, &roots).unwrap();
    {
        let d = c.db.lock().unwrap();
        d.conn
            .execute(
                "UPDATE deliveries SET delivered_path = ?1 WHERE delivery_id = ?2",
                rusqlite::params![safepath::display_path(&out).display().to_string(), id],
            )
            .unwrap();
    }
    let done = c
        .mgr
        .transition(&id, DeliveryStatus::Delivered, None)
        .unwrap();

    assert_eq!(done.status, DeliveryStatus::Delivered);
    assert!(
        done.delivered_path.is_some(),
        "delivered_path must be recorded"
    );
    assert_eq!(fs::read(&out).unwrap(), b"the payload");
    assert!(
        c.src_dir.join("DigiPet_Test_Resume.txt").exists(),
        "source survives"
    );
    assert!(
        c.fake.portal_position().is_none(),
        "portal is gone afterwards"
    );

    // The full audit trail, in order. CREATED is the initial row rather than a
    // transition, so the first recorded event is the move into FILE_FOUND.
    let history: Vec<String> = c
        .mgr
        .events(&id)
        .iter()
        .map(|(_, t, _)| t.clone())
        .collect();
    assert_eq!(
        history,
        vec![
            "FILE_FOUND",
            "CAT_GOING_TO_FILE",
            "CAT_PICKING_UP",
            "CAT_CARRYING",
            "CAT_GOING_TO_DESTINATION",
            "CAT_DROPPING",
            "DELIVERING_FILE",
            "DELIVERED",
        ]
    );
}

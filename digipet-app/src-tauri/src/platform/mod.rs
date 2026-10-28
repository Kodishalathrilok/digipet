//! Platform abstraction for the overlay.
//!
//! Everything OS-specific lives behind this trait so a macOS backend can be
//! added later without touching the app layer. The trait is written in terms of
//! what the overlay *needs* rather than in terms of Win32 primitives:
//!
//!   - "run the pet and tell me when the user interacts with it", not
//!     "create a WS_EX_LAYERED window"
//!   - "make the visual layer ignore the cursor", not "set WS_EX_TRANSPARENT"
//!
//! macOS has direct equivalents for both halves of the split -- an `NSWindow`
//! with `ignoresMouseEvents` for the visual layer, and a shaped child window
//! for the hit surface -- so the shape should port.
//!
//! Note that the platform layer owns position and animation, not the app layer.
//! That is deliberate: the hit surface has to sit exactly where the sprite is
//! drawn, and two owners would drift under load, producing a bug whose only
//! symptom is "clicking the pet sometimes does nothing".

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

pub mod error;
pub use error::{PlatformError, Result};

#[cfg(target_os = "windows")]
pub mod windows;

use crate::sprites::SpriteBank;

/// A rectangle in physical (unscaled) screen pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// A hard 0-or-255 alpha mask describing which pixels are solid to the mouse.
///
/// Kept separate from the artwork's own alpha because Windows treats *any*
/// non-zero alpha as solid on a layered window. With soft edges and a keyed
/// drop shadow, the un-thresholded region measured 1.20x the body area -- the
/// pet's shadow would have been clickable and droppable.
pub struct HitMask {
    pub w: i32,
    pub h: i32,
    pub bits: Vec<u8>,
}

impl HitMask {
    pub fn solid_at(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || x >= self.w || y >= self.h {
            return false;
        }
        self.bits[(y * self.w + x) as usize] != 0
    }
}

/// What the pet is doing. This drives the clocks, and therefore the CPU cost:
/// only `Walking` schedules any frames at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PetState {
    Walking,
    Idle,
    Sleeping,
}

/// The pet's state, plus the bookkeeping needed to stand down for a fullscreen
/// app and come back to exactly what it was doing.
///
/// This lives in the platform layer on purpose. The app layer used to keep its
/// own copy of "what should the pet be doing", seeded once at startup and never
/// updated -- so after a fullscreen game the pet resumed the *startup* state
/// rather than the live one. Two owners of one fact is the bug; this type is
/// the single owner.
pub struct StateCell {
    current: AtomicU32,
    saved: AtomicU32,
    suspended: AtomicBool,
}

fn code(s: PetState) -> u32 {
    match s {
        PetState::Walking => 0,
        PetState::Idle => 1,
        PetState::Sleeping => 2,
    }
}

fn decode(v: u32) -> PetState {
    match v {
        1 => PetState::Idle,
        2 => PetState::Sleeping,
        _ => PetState::Walking,
    }
}

impl StateCell {
    pub fn new(s: PetState) -> Self {
        Self {
            current: AtomicU32::new(code(s)),
            saved: AtomicU32::new(code(s)),
            suspended: AtomicBool::new(false),
        }
    }

    /// What the pet is doing right now. While suspended this is `Sleeping`, so
    /// the render loop schedules no frames.
    pub fn current(&self) -> PetState {
        decode(self.current.load(Ordering::Acquire))
    }

    /// What the pet will be doing once it is no longer suspended.
    pub fn requested(&self) -> PetState {
        if self.suspended.load(Ordering::Acquire) {
            decode(self.saved.load(Ordering::Acquire))
        } else {
            self.current()
        }
    }

    pub fn is_suspended(&self) -> bool {
        self.suspended.load(Ordering::Acquire)
    }

    /// Ask for a state. A request made while suspended is remembered and
    /// applied on resume rather than being silently lost.
    pub fn request(&self, s: PetState) {
        if self.suspended.load(Ordering::Acquire) {
            self.saved.store(code(s), Ordering::Release);
        } else {
            self.current.store(code(s), Ordering::Release);
        }
    }

    /// Stand down: remember the live state and go quiet. Idempotent -- a second
    /// suspend must not overwrite what the first one saved.
    pub fn suspend(&self) {
        if self.suspended.swap(true, Ordering::AcqRel) {
            return;
        }
        self.saved
            .store(self.current.load(Ordering::Acquire), Ordering::Release);
        self.current
            .store(code(PetState::Sleeping), Ordering::Release);
    }

    /// Come back to whatever was requested. No-op if not suspended.
    pub fn resume(&self) {
        if !self.suspended.swap(false, Ordering::AcqRel) {
            return;
        }
        self.current
            .store(self.saved.load(Ordering::Acquire), Ordering::Release);
    }
}

/// What the overlay reports back to the app layer.
#[derive(Debug, Clone)]
pub enum OverlayEvent {
    /// Files were dropped on a solid pixel. Paths are exactly as the shell gave
    /// them; validation happens later and separately.
    FilesDropped {
        paths: Vec<PathBuf>,
        x: i32,
        y: i32,
    },
    Pressed {
        x: i32,
        y: i32,
    },
    /// The pet's position changed, for any reason -- dragged, or walking to a
    /// delivery. Not "the user is dragging": anything that has to stay with the
    /// cat needs to hear about both, and the pet loop cannot tell them apart by
    /// the time it applies the move.
    Moved {
        x: i32,
        y: i32,
    },
    Released,
    /// Cursor is over the pet's solid pixels.
    Hovered,
    /// The pet arrived at the x set by `set_move_target`.
    ReachedTarget {
        x: i32,
    },
    /// The push-to-talk control went down.
    ///
    /// Reported as an overlay event rather than handled in the platform layer
    /// so that layer never learns what talking is for. A macOS backend emits
    /// the same pair from its own key monitor, and the app layer does not
    /// change.
    TalkPressed,
    /// The push-to-talk control came back up. Always follows a `TalkPressed`.
    TalkReleased,
    /// The user asked to show or hide the request panel.
    PanelToggled,
}

pub type EventSink = Box<dyn Fn(OverlayEvent) + Send + Sync + 'static>;

/// An opaque native window handle handed to us by the app framework.
#[derive(Debug, Clone, Copy)]
pub struct RawWindow(pub isize);

pub trait Overlay: Send + Sync {
    /// Work area of the primary display, in physical pixels.
    fn work_area(&self) -> Result<Rect>;

    /// Create the surfaces and start the pet loop.
    fn start(&self, bank: Arc<SpriteBank>, sink: EventSink) -> Result<()>;

    /// Change what the pet is doing. Only `Walking` schedules frames.
    fn set_state(&self, state: PetState) -> Result<()>;

    /// Play a named clip from its first frame.
    ///
    /// Whether it loops and how fast it runs come from the art's own manifest,
    /// not from the caller: the app layer knows the cat is thinking, and the
    /// artwork knows what thinking looks like and how long it should take.
    ///
    /// An unknown name is not an error -- art can be missing or renamed, and a
    /// companion that refuses to run because it has no yawn is worse than one
    /// that simply sits there.
    fn play_clip(&self, name: &str) -> Result<()>;

    /// Current top-left of the pet, in screen pixels.
    fn position(&self) -> (i32, i32);

    /// Show or hide both surfaces. Low-level; prefer suspend/resume, which also
    /// handle the pet's state.
    fn set_visible(&self, visible: bool) -> Result<()>;

    /// Stand down completely: hide both surfaces and go quiet, remembering what
    /// the pet was doing. Idempotent.
    fn suspend(&self) -> Result<()>;

    /// Undo `suspend`, returning to whatever state was live (or was requested
    /// while suspended). No-op if not suspended.
    fn resume(&self) -> Result<()>;

    /// What the pet will be doing once visible -- the live state, or the
    /// pending one if currently suspended.
    fn requested_state(&self) -> PetState;

    /// Retained so a host framework's own window can be neutralised if one is
    /// ever put back in front of the pet.
    fn make_visual_click_through(&self, visual: RawWindow) -> Result<()>;

    /// Send a path to the OS trash / Recycle Bin. Never a permanent delete.
    fn move_to_trash(&self, path: &Path) -> Result<()>;

    /// Ask the user to confirm a destructive action.
    ///
    /// Must be a real OS dialog: the visual surface is permanently
    /// click-through, so nothing drawn there can ever be clicked. Every
    /// interactive UI in this app has to be a separate native window.
    fn confirm(&self, title: &str, body: &str) -> Result<bool>;

    /// Walk toward this screen x, stopping on arrival and emitting
    /// `ReachedTarget`. `None` returns the pet to its normal patrol.
    ///
    /// Reuses the existing motion clock -- there is one movement loop in this
    /// program and delivery does not get a second one.
    fn set_move_target(&self, x: Option<i32>) -> Result<()>;

    /// Show the fetch portal at a screen x, or hide it with `None`.
    ///
    /// Position and visibility only; the portal has no artwork yet. It exists
    /// solely while a delivery is running -- a permanently visible portal
    /// would be UI, and this is behaviour.
    fn set_portal(&self, x: Option<i32>) -> Result<()>;

    /// Where the portal is, if it is showing.
    fn portal_position(&self) -> Option<i32>;

    /// Is the foreground window fullscreen (a game, a video, a presentation)?
    fn foreground_is_fullscreen(&self) -> Result<bool>;
}

pub fn backend() -> Result<Box<dyn Overlay>> {
    #[cfg(target_os = "windows")]
    {
        Ok(Box::new(windows::WindowsOverlay::new()?))
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err(PlatformError::Unsupported(
            "only Windows is implemented in this spike",
        ))
    }
}

#[cfg(test)]
mod state_tests {
    use super::*;

    #[test]
    fn walking_survives_a_fullscreen_round_trip() {
        let c = StateCell::new(PetState::Walking);
        c.suspend();
        c.resume();
        assert_eq!(c.current(), PetState::Walking);
    }

    #[test]
    fn idle_survives_a_fullscreen_round_trip() {
        let c = StateCell::new(PetState::Walking);
        c.request(PetState::Idle);
        c.suspend();
        c.resume();
        assert_eq!(c.current(), PetState::Idle);
    }

    #[test]
    fn sleeping_survives_a_fullscreen_round_trip() {
        let c = StateCell::new(PetState::Walking);
        c.request(PetState::Sleeping);
        c.suspend();
        c.resume();
        assert_eq!(c.current(), PetState::Sleeping);
    }

    #[test]
    fn suspended_pet_schedules_nothing() {
        // The render loop only schedules frames while Walking, so a suspended
        // pet must not report Walking however it got there.
        let c = StateCell::new(PetState::Walking);
        c.suspend();
        assert_eq!(c.current(), PetState::Sleeping);
        assert!(c.is_suspended());
    }

    #[test]
    fn a_request_made_while_suspended_is_applied_on_resume() {
        let c = StateCell::new(PetState::Walking);
        c.suspend();
        c.request(PetState::Sleeping);
        assert_eq!(c.current(), PetState::Sleeping, "still quiet while hidden");
        c.resume();
        assert_eq!(c.current(), PetState::Sleeping);
    }

    #[test]
    fn double_suspend_does_not_clobber_the_saved_state() {
        let c = StateCell::new(PetState::Idle);
        c.suspend();
        c.suspend(); // a second fullscreen edge must not save "Sleeping"
        c.resume();
        assert_eq!(c.current(), PetState::Idle);
    }

    #[test]
    fn resume_without_suspend_is_a_no_op() {
        let c = StateCell::new(PetState::Idle);
        c.resume();
        assert_eq!(c.current(), PetState::Idle);
        assert!(!c.is_suspended());
    }

    #[test]
    fn requested_reports_the_pending_state_while_suspended() {
        let c = StateCell::new(PetState::Walking);
        c.suspend();
        c.request(PetState::Idle);
        assert_eq!(c.requested(), PetState::Idle);
        assert_eq!(c.current(), PetState::Sleeping);
    }
}

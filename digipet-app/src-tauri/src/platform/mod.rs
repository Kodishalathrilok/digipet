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

/// What the overlay reports back to the app layer.
#[derive(Debug, Clone)]
pub enum OverlayEvent {
    /// Files were dropped on a solid pixel. Paths are exactly as the shell gave
    /// them; validation happens later and separately.
    FilesDropped { paths: Vec<PathBuf>, x: i32, y: i32 },
    Pressed { x: i32, y: i32 },
    Moved { x: i32, y: i32 },
    Released,
    /// Cursor is over the pet's solid pixels.
    Hovered,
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

    /// Current top-left of the pet, in screen pixels.
    fn position(&self) -> (i32, i32);

    /// Show or hide both surfaces -- used to stand down for fullscreen apps.
    fn set_visible(&self, visible: bool) -> Result<()>;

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
        Err(PlatformError::Unsupported("only Windows is implemented in this spike"))
    }
}

//! Windows implementation of the overlay.
//!
//! # Why this looks the way it does
//!
//! The first version of this spike idled at 67% of one core. The cause was not
//! the click-through mechanism (~0.2%) but the renderer: a full-work-area
//! WebView2 surface being composited every frame. This version removes the
//! webview from the render path entirely.
//!
//! Four rules, in rough order of how much they saved:
//!
//! 1. **Small moving windows.** Both surfaces are sprite-sized and repositioned
//!    with `SetWindowPos`. A 384x152 surface is ~35x less pixel work than
//!    1920x1080, and DWM composites correspondingly less.
//! 2. **Everything preloaded.** One DIB section per animation frame is created
//!    at startup. A frame change is `SelectObject` + `UpdateLayeredWindow` --
//!    no decode, no premultiply, no allocation, no drawing.
//! 3. **Separate clocks.** Animation and motion have independent periods and
//!    the loop sleeps until whichever is due first. They are not tied together.
//! 4. **No frames when nothing changes.** An idle or sleeping pet cancels the
//!    timer and blocks in `MsgWaitForMultipleObjectsEx`, so the thread is not
//!    scheduled at all until something wakes it.
//!
//! # Architecture
//!
//!   Visual surface  layered, per-pixel alpha, permanently WS_EX_TRANSPARENT.
//!                   Never hit-tests, so effects may bleed outside the body.
//!   Hit surface     layered, per-pixel alpha, a hard-thresholded mask at
//!                   alpha 1: invisible but solid to the mouse. Owns
//!                   hit-testing, dragging and the IDropTarget.
//!
//! The split is mandatory, not stylistic. A WebView2 window is
//! DirectComposition-composited and hit-tests over its whole rect regardless of
//! canvas alpha, so it can never be the hit surface. And toggling
//! WS_EX_TRANSPARENT from a cursor poll was measured losing 6 of 20 fast file
//! drops, because OLE only re-resolves a drop target on a mouse move.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicIsize, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::core::{implement, w, PCWSTR};
use windows::Win32::Foundation::{
    CloseHandle, COLORREF, HANDLE, HWND, LPARAM, LRESULT, POINT, POINTL, RECT, SIZE, WPARAM,
};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, IDataObject, CLSCTX_ALL, COINIT_APARTMENTTHREADED,
    DVASPECT_CONTENT, FORMATETC, TYMED_HGLOBAL,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Memory::{GlobalLock, GlobalUnlock};
use windows::Win32::System::Ole::{
    IDropTarget, IDropTarget_Impl, OleInitialize, OleUninitialize, RegisterDragDrop,
    ReleaseStgMedium, RevokeDragDrop, CF_HDROP, DROPEFFECT, DROPEFFECT_COPY, DROPEFFECT_NONE,
};
use windows::Win32::System::SystemServices::MODIFIERKEYS_FLAGS;
use windows::Win32::System::Threading::{
    CancelWaitableTimer, CreateWaitableTimerExW, GetCurrentThreadId, SetWaitableTimer,
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
};
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, RegisterHotKey, ReleaseCapture, SetCapture, UnregisterHotKey, MOD_CONTROL,
    MOD_NOREPEAT, MOD_SHIFT, VK_D, VK_F,
};
use windows::Win32::UI::Shell::{
    DragQueryFileW, FileOperation, IFileOperation, IShellItem, SHCreateItemFromParsingName,
    SHQueryUserNotificationState, FOFX_EARLYFAILURE, FOFX_RECYCLEONDELETE, FOF_NOCONFIRMATION,
    FOF_SILENT, HDROP, QUNS_PRESENTATION_MODE, QUNS_RUNNING_D3D_FULL_SCREEN,
};
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::sprites::SpriteBank;

use super::{
    EventSink, Overlay, OverlayEvent, PetState, PlatformError, RawWindow, Rect, Result, StateCell,
};

const CLASS_VISUAL: PCWSTR = w!("DigipetVisualSurface");
const CLASS_HIT: PCWSTR = w!("DigipetHitSurface");

const WM_WAKE: u32 = WM_APP + 1;
const WM_SETSTATE: u32 = WM_APP + 2;
const WM_SETVISIBLE: u32 = WM_APP + 3;

/// Animation rate. Sprite work does not need 60fps; this cycle reads correctly
/// at 10fps and costs six times less than running it at display rate.
const ANIM_PERIOD_MS: i64 = 100;
/// Position update rate. Deliberately independent of the animation clock.
const MOVE_PERIOD_MS: i64 = 33;
/// Pixels per motion step.
const WALK_SPEED: i32 = 2;

/// Push-to-talk: Ctrl+Shift+D.
///
/// `RegisterHotKey` works regardless of which window has focus, which is the
/// whole requirement -- the pet has no focus and must never take it.
const HOTKEY_TALK: i32 = 1;
/// Show/hide the request panel: Ctrl+Shift+F.
const HOTKEY_PANEL: i32 = 2;
/// How often to check whether the talk key is still down.
///
/// `WM_HOTKEY` fires on press only; Windows sends nothing on release. So the
/// key is polled, but *only* while a press is being held -- an idle pet is
/// still woken by nothing at all.
const TALK_POLL_MS: i64 = 33;

// ---------------------------------------------------------------- shared

struct Shared {
    visual: AtomicIsize,
    hit: AtomicIsize,
    thread_id: AtomicU32,
    x: AtomicI32,
    y: AtomicI32,
    dir: AtomicI32,
    /// Walk toward this x when set; i32::MIN means "no target, patrol".
    move_target: AtomicI32,
    /// Portal x, or i32::MIN when hidden. Position only -- no artwork yet.
    portal_x: AtomicI32,
    frame: AtomicU32,
    /// The frame the running clip stops on, or -1 when no clip is playing.
    ///
    /// A clip is played by walking `frame` from wherever it starts up to this
    /// index and then stopping -- never wrapping. Wrapping is right for a walk
    /// cycle and wrong for a fetch, which is a sequence of events with an end.
    clip_end: AtomicI32,
    /// Which leg of the fetch runs next. The delivery asks twice.
    clip_leg: AtomicI32,
    /// First frame of the running clip, for looping back.
    clip_start: AtomicI32,
    /// Milliseconds per frame for the running clip.
    clip_period: AtomicI32,
    /// Repeat rather than stop at the end.
    clip_loop: AtomicBool,
    /// Emit `ReachedTarget` when the clip ends.
    ///
    /// True only for the fetch, whose two legs are what the delivery waits on.
    /// A thinking or sleeping clip is what the cat looks like, not a step in a
    /// delivery, and must not advance one.
    clip_reports: AtomicBool,
    state: StateCell,
    dragging: AtomicBool,
    drag_offset: Mutex<(i32, i32)>,
    bank: RwLock<Option<Arc<SpriteBank>>>,
    sink: RwLock<Option<EventSink>>,
    work: Mutex<Rect>,
}

impl Shared {
    fn hwnd_hit(&self) -> Option<HWND> {
        let v = self.hit.load(Ordering::Acquire);
        (v != 0).then(|| HWND(v as *mut _))
    }
    fn emit(&self, ev: OverlayEvent) {
        if let Some(s) = self.sink.read().unwrap().as_ref() {
            s(ev);
        }
    }
    /// Screen-space hit test against the current frame's thresholded mask.
    fn hit_test(&self, sx: i32, sy: i32) -> bool {
        let Some(bank) = self.bank.read().unwrap().clone() else {
            return false;
        };
        let (px, py) = (
            self.x.load(Ordering::Acquire),
            self.y.load(Ordering::Acquire),
        );
        let (lx, ly) = (sx - px, sy - py);
        if lx < 0 || ly < 0 || lx >= bank.w || ly >= bank.h {
            return false;
        }
        let f = self.frame.load(Ordering::Acquire) as usize % bank.len();
        bank.frames[f].mask[(ly * bank.w + lx) as usize] != 0
    }
}

pub struct WindowsOverlay {
    shared: Arc<Shared>,
}

unsafe impl Send for WindowsOverlay {}
unsafe impl Sync for WindowsOverlay {}

impl WindowsOverlay {
    /// The fetch clip, if the loaded art has one.
    fn fetch_clip(&self) -> Option<crate::sprites::Clip> {
        self.shared
            .bank
            .read()
            .ok()?
            .as_ref()
            .and_then(|b| b.clip("fetch"))
    }

    /// How long a frame of this clip is held, from the art's manifest.
    fn clip_period_ms(&self, name: &str) -> i64 {
        self.shared
            .bank
            .read()
            .ok()
            .and_then(|b| b.as_ref().map(|b| b.period_ms(name)))
            .unwrap_or(ANIM_PERIOD_MS)
    }

    /// The first frame of the resting pose.
    fn rest_start(&self) -> Option<u32> {
        self.shared
            .bank
            .read()
            .ok()?
            .as_ref()
            .and_then(|b| b.clip("rest"))
            .map(|c| c.start as u32)
    }

    pub fn new() -> Result<Self> {
        unsafe {
            // Physical pixels everywhere. A DPI-unaware component exchanging
            // screen coordinates with a DPI-aware one silently gets virtualised
            // values and every point lands somewhere else.
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }
        Ok(Self {
            shared: Arc::new(Shared {
                visual: AtomicIsize::new(0),
                hit: AtomicIsize::new(0),
                thread_id: AtomicU32::new(0),
                x: AtomicI32::new(0),
                y: AtomicI32::new(0),
                dir: AtomicI32::new(1),
                move_target: AtomicI32::new(i32::MIN),
                portal_x: AtomicI32::new(i32::MIN),
                clip_end: AtomicI32::new(-1),
                clip_leg: AtomicI32::new(0),
                clip_start: AtomicI32::new(0),
                clip_period: AtomicI32::new(100),
                clip_loop: AtomicBool::new(false),
                clip_reports: AtomicBool::new(false),
                frame: AtomicU32::new(0),
                // Sitting still until something asks it to move.
                state: StateCell::new(PetState::Idle),
                dragging: AtomicBool::new(false),
                drag_offset: Mutex::new((0, 0)),
                bank: RwLock::new(None),
                sink: RwLock::new(None),
                work: Mutex::new(Rect {
                    x: 0,
                    y: 0,
                    w: 0,
                    h: 0,
                }),
            }),
        })
    }
}

// ---------------------------------------------------------------- surfaces

/// A layered window plus one preloaded DIB per animation frame.
///
/// The bitmaps are created once. Presenting a frame is a `SelectObject` and an
/// `UpdateLayeredWindow` against memory that is already in the right format --
/// no copy, no allocation, no drawing.
struct Surface {
    hwnd: HWND,
    dc: HDC,
    bitmaps: Vec<HBITMAP>,
    w: i32,
    h: i32,
    current: usize,
}

impl Surface {
    unsafe fn new(hwnd: HWND, w: i32, h: i32, buffers: &[&[u8]]) -> Result<Surface> {
        let screen = GetDC(None);
        let dc = CreateCompatibleDC(Some(screen));
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bitmaps = Vec::with_capacity(buffers.len());
        for buf in buffers {
            let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
            let bmp = CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)?;
            if !bits.is_null() {
                std::ptr::copy_nonoverlapping(buf.as_ptr(), bits as *mut u8, buf.len());
            }
            bitmaps.push(bmp);
        }
        ReleaseDC(None, screen);
        Ok(Surface {
            hwnd,
            dc,
            bitmaps,
            w,
            h,
            current: usize::MAX,
        })
    }

    /// Present frame `i` at screen position (x, y).
    unsafe fn present(&mut self, i: usize, x: i32, y: i32) {
        let i = i % self.bitmaps.len();
        if self.current != i {
            SelectObject(self.dc, self.bitmaps[i].into());
            self.current = i;
        }
        let mut pos = POINT { x, y };
        let mut size = SIZE {
            cx: self.w,
            cy: self.h,
        };
        let mut src = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        let r = UpdateLayeredWindow(
            self.hwnd,
            None,
            Some(&mut pos),
            Some(&mut size),
            Some(self.dc),
            Some(&mut src),
            COLORREF(0),
            Some(&blend),
            ULW_ALPHA,
        );
        // A failed present leaves an invisible, un-hit-testable window that
        // still reports visible=true and the right rect from every query --
        // report it rather than letting it look like "click-through works".
        if let Err(e) = r {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "[render] UpdateLayeredWindow FAILED hwnd={:?} {}x{} at {},{}: {e:?}",
                    self.hwnd.0, self.w, self.h, x, y
                );
            }
        }
    }

    /// Move without re-presenting pixels -- cheaper than UpdateLayeredWindow
    /// when only the position changed.
    unsafe fn reposition(&self, x: i32, y: i32) {
        let _ = SetWindowPos(
            self.hwnd,
            Some(HWND_TOPMOST),
            x,
            y,
            self.w,
            self.h,
            SWP_NOACTIVATE | SWP_NOREDRAW | SWP_NOSIZE,
        );
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe {
            for b in &self.bitmaps {
                let _ = DeleteObject((*b).into());
            }
            let _ = DeleteDC(self.dc);
        }
    }
}

// ---------------------------------------------------------------- drop target

#[implement(IDropTarget)]
struct HitDropTarget {
    shared: Arc<Shared>,
}

fn extract_paths(data: &IDataObject) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let fmt = FORMATETC {
        cfFormat: CF_HDROP.0,
        ptd: std::ptr::null_mut(),
        dwAspect: DVASPECT_CONTENT.0,
        lindex: -1,
        tymed: TYMED_HGLOBAL.0 as u32,
    };
    unsafe {
        let Ok(mut medium) = data.GetData(&fmt) else {
            return out;
        };
        let hglobal = medium.u.hGlobal;
        let ptr = GlobalLock(hglobal);
        if !ptr.is_null() {
            let hdrop = HDROP(ptr);
            let count = DragQueryFileW(hdrop, 0xFFFF_FFFF, None);
            for i in 0..count {
                let needed = DragQueryFileW(hdrop, i, None);
                let mut buf = vec![0u16; needed as usize + 1];
                let got = DragQueryFileW(hdrop, i, Some(&mut buf));
                if got > 0 {
                    out.push(PathBuf::from(String::from_utf16_lossy(
                        &buf[..got as usize],
                    )));
                }
            }
            let _ = GlobalUnlock(hglobal);
        }
        ReleaseStgMedium(&mut medium);
    }
    out
}

impl IDropTarget_Impl for HitDropTarget_Impl {
    fn DragEnter(
        &self,
        _d: windows::core::Ref<'_, IDataObject>,
        _k: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        // A drag is a wake reason: the pet should react even from sleep.
        wake(&self.shared);
        unsafe {
            *effect = if self.shared.hit_test(pt.x, pt.y) {
                DROPEFFECT_COPY
            } else {
                DROPEFFECT_NONE
            }
        };
        Ok(())
    }

    fn DragOver(
        &self,
        _k: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        unsafe {
            *effect = if self.shared.hit_test(pt.x, pt.y) {
                DROPEFFECT_COPY
            } else {
                DROPEFFECT_NONE
            }
        };
        Ok(())
    }

    fn DragLeave(&self) -> windows::core::Result<()> {
        Ok(())
    }

    fn Drop(
        &self,
        data: windows::core::Ref<'_, IDataObject>,
        _k: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        if !self.shared.hit_test(pt.x, pt.y) {
            unsafe { *effect = DROPEFFECT_NONE };
            return Ok(());
        }
        if let Some(d) = data.as_ref() {
            let paths = extract_paths(d);
            if !paths.is_empty() {
                self.shared.emit(OverlayEvent::FilesDropped {
                    paths,
                    x: pt.x,
                    y: pt.y,
                });
            }
        }
        // COPY, never MOVE: accepting MOVE tells the source it may delete the
        // original.
        unsafe { *effect = DROPEFFECT_COPY };
        Ok(())
    }
}

// ---------------------------------------------------------------- wndproc

fn wake(shared: &Arc<Shared>) {
    let tid = shared.thread_id.load(Ordering::Acquire);
    if tid != 0 {
        unsafe {
            let _ = PostThreadMessageW(tid, WM_WAKE, WPARAM(0), LPARAM(0));
        }
    }
}

unsafe extern "system" fn hit_wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const Shared;
    if ptr.is_null() {
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
    // Reconstruct an Arc view without taking ownership.
    let shared = &*ptr;

    match msg {
        WM_LBUTTONDOWN => {
            let mut pt = POINT::default();
            let _ = GetCursorPos(&mut pt);
            if shared.hit_test(pt.x, pt.y) {
                let (px, py) = (
                    shared.x.load(Ordering::Acquire),
                    shared.y.load(Ordering::Acquire),
                );
                *shared.drag_offset.lock().unwrap() = (pt.x - px, pt.y - py);
                shared.dragging.store(true, Ordering::Release);
                SetCapture(hwnd);
                shared.emit(OverlayEvent::Pressed { x: pt.x, y: pt.y });
            }
            LRESULT(0)
        }
        WM_MOUSEMOVE => {
            if shared.dragging.load(Ordering::Acquire) {
                let mut pt = POINT::default();
                let _ = GetCursorPos(&mut pt);
                let (dx, dy) = *shared.drag_offset.lock().unwrap();
                shared.x.store(pt.x - dx, Ordering::Release);
                shared.y.store(pt.y - dy, Ordering::Release);
                // Dragging is a wake reason -- the surfaces must follow the
                // cursor even though no clock is running.
                // The loop announces the move once it has been applied, so
                // there is no emit here: waking it is enough.
                let tid = shared.thread_id.load(Ordering::Acquire);
                if tid != 0 {
                    let _ = PostThreadMessageW(tid, WM_WAKE, WPARAM(0), LPARAM(0));
                }
            } else {
                // Hover counts as attention: wake so the pet can react.
                shared.emit(OverlayEvent::Hovered);
            }
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            if shared.dragging.swap(false, Ordering::AcqRel) {
                let _ = ReleaseCapture();
                shared.emit(OverlayEvent::Released);
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

unsafe extern "system" fn visual_wndproc(h: HWND, m: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    DefWindowProcW(h, m, w, l)
}

// ---------------------------------------------------------------- pet thread

struct Clocks {
    next_anim: i64,
    next_move: i64,
    /// Only consulted while a talk press is being held.
    next_talk: i64,
}

/// Milliseconds since the pet started, from a monotonic clock.
///
/// Deliberately not wall-clock. `SystemTime` moves when the machine's clock is
/// corrected -- an NTP step, a timezone change, a user setting the clock -- and
/// every animation deadline here is a comparison against it. A backwards step
/// would freeze the cat until wall-clock caught up; a forwards one would fire
/// every pending deadline at once and flush a clip in a single frame.
fn now_ms() -> i64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as i64
}

/// When a clock that just fired is next due.
///
/// Advancing from the *deadline* rather than from now is what keeps a clip
/// playing at its true rate: waking is always a little late, and adding the
/// period to the wake time banks that lateness into every subsequent frame, so
/// a clip under load runs slower and slower. Adding it to the deadline instead
/// lets an early frame make up for a late one.
///
/// The catch-up is bounded. After a real stall -- the machine slept, or a
/// fullscreen game had the GPU -- the honest thing is to carry on from now
/// rather than replay the frames that were missed in one burst.
fn next_due(deadline: i64, now: i64, period: i64) -> i64 {
    let next = deadline + period;
    if next <= now - period {
        now + period
    } else {
        next
    }
}

unsafe fn pet_thread(shared: Arc<Shared>, bank: Arc<SpriteBank>, effects: bool) -> Result<()> {
    let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    OleInitialize(None).map_err(|_| PlatformError::Other("OleInitialize failed".into()))?;

    shared
        .thread_id
        .store(GetCurrentThreadId(), Ordering::Release);

    let hinst = GetModuleHandleW(None).unwrap();
    for (name, proc) in [
        (
            CLASS_VISUAL,
            Some(visual_wndproc as unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT),
        ),
        (
            CLASS_HIT,
            Some(hit_wndproc as unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT),
        ),
    ] {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: proc,
            hInstance: hinst.into(),
            lpszClassName: name,
            hCursor: LoadCursorW(None, IDC_HAND).unwrap_or_default(),
            ..Default::default()
        };
        RegisterClassExW(&wc);
    }

    let (w, h) = (bank.w, bank.h);

    // Visual surface: never hit-tests, so effects may bleed outside the body.
    let visual = CreateWindowExW(
        WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        CLASS_VISUAL,
        w!("digipet"),
        WS_POPUP,
        0,
        0,
        w,
        h,
        None,
        None,
        Some(hinst.into()),
        None,
    )?;

    // Hit surface: same geometry, thresholded ghost mask.
    let hit = CreateWindowExW(
        WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        CLASS_HIT,
        w!("digipet hit surface"),
        WS_POPUP,
        0,
        0,
        w,
        h,
        None,
        None,
        Some(hinst.into()),
        None,
    )?;

    SetWindowLongPtrW(hit, GWLP_USERDATA, Arc::as_ptr(&shared) as isize);
    shared.visual.store(visual.0 as isize, Ordering::Release);
    shared.hit.store(hit.0 as isize, Ordering::Release);

    // Build the preloaded surfaces. Effects are baked into the frame buffers
    // at startup rather than drawn per frame, so "effects on" costs nothing at
    // runtime. An animated effect (flickering fire) would need either more
    // preloaded frames or genuine per-frame work -- this trick does not
    // generalise to everything.
    let visual_bufs: Vec<Vec<u8>> = if effects {
        bank.frames
            .iter()
            .map(|f| bake_glow(&f.bgra, w, h))
            .collect()
    } else {
        Vec::new()
    };
    let visual_refs: Vec<&[u8]> = if effects {
        visual_bufs.iter().map(|b| b.as_slice()).collect()
    } else {
        bank.frames.iter().map(|f| f.bgra.as_slice()).collect()
    };
    let ghost_refs: Vec<&[u8]> = bank.frames.iter().map(|f| f.ghost.as_slice()).collect();

    let mut vis_surf = Surface::new(visual, w, h, &visual_refs)?;
    let mut hit_surf = Surface::new(hit, w, h, &ghost_refs)?;

    let _ = ShowWindow(visual, SW_SHOWNOACTIVATE);
    let _ = ShowWindow(hit, SW_SHOWNOACTIVATE);

    let dt: IDropTarget = HitDropTarget {
        shared: shared.clone(),
    }
    .into();
    let _ = RegisterDragDrop(hit, &dt);

    // Present the first frame.
    let (mut x, mut y) = (
        shared.x.load(Ordering::Acquire),
        shared.y.load(Ordering::Acquire),
    );
    vis_surf.present(0, x, y);
    hit_surf.present(0, x, y);

    // NOTE: do not try to verify rendering by reading the screen from this
    // thread. GetPixel on the screen DC needs the calling thread to pump
    // messages while DWM services the readback, and this thread is inside the
    // call -- it deadlocks. Verify from another process instead.

    // High-resolution waitable timer. Not a WM_TIMER and not a sleep loop: it
    // can be cancelled outright, which is what makes a genuinely idle pet cost
    // nothing.
    let timer: HANDLE = CreateWaitableTimerExW(
        None,
        None,
        // Auto-reset, deliberately. A manual-reset timer stays signalled after
        // it fires, and CancelWaitableTimer does not clear that state -- so a
        // wait on the cancelled handle returns instantly, forever.
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
        // TIMER_MODIFY_STATE | SYNCHRONIZE
        0x0002 | 0x0010_0000,
    )?;

    let mut clocks = Clocks {
        next_anim: now_ms() + ANIM_PERIOD_MS,
        next_move: now_ms() + MOVE_PERIOD_MS,
        next_talk: 0,
    };

    // Push-to-talk. Registered with no window, so `WM_HOTKEY` arrives as a
    // thread message and is handled in the drain loop below rather than in a
    // window proc. MOD_NOREPEAT so holding the key is one press, not a stream.
    let talk_registered = RegisterHotKey(
        None,
        HOTKEY_TALK,
        MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
        VK_D.0 as u32,
    )
    .is_ok();
    if !talk_registered {
        // Someone else owns Ctrl+Shift+D. Say so rather than leaving the user
        // pressing a key that will never do anything.
        eprintln!("[hotkey] could not register Ctrl+Shift+D -- push-to-talk unavailable");
    }
    let panel_registered = RegisterHotKey(
        None,
        HOTKEY_PANEL,
        MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
        VK_F.0 as u32,
    )
    .is_ok();
    if !panel_registered {
        eprintln!("[hotkey] could not register Ctrl+Shift+F -- panel toggle unavailable");
    }
    let mut talking = false;
    // The frame currently on screen, as opposed to the frame that should be.
    //
    // A pose can be set from outside the animation clock -- `play_clip("rest")`
    // when the cat wakes is a single frame, so no clock ever fires for it --
    // and until this was tracked such a change went undrawn. Waking a sleeping
    // cat reset its state and its idle timer but left it curled up on screen
    // until some later clip happened to repaint it.
    let mut shown: Option<usize> = None;

    // Clip playback rate, from the manifest the frames were built with.

    loop {
        let state = shared.state.current();
        let dragging = shared.dragging.load(Ordering::Acquire);
        let animating = matches!(state, PetState::Walking);
        // A clip suppresses the walk: the fetch sequence draws the cat's
        // movement itself, and the window must not slide while it plays.
        let clip_running = shared.clip_end.load(Ordering::Acquire) >= 0;
        let moving = animating && !dragging && !clip_running;

        // Decide the next deadline from whichever clock is due first. When
        // none is running there is no deadline at all and the thread simply
        // blocks on the message queue.
        let mut deadline: Option<i64> = None;
        let soonest = |d: i64, cur: Option<i64>| Some(cur.map_or(d, |c: i64| c.min(d)));
        if animating || clip_running {
            deadline = soonest(clocks.next_anim, deadline);
        }
        if moving {
            deadline = soonest(clocks.next_move, deadline);
        }
        if talking {
            deadline = soonest(clocks.next_talk, deadline);
        }

        if let Some(d) = deadline {
            let delta = (d - now_ms()).max(0);
            // Negative = relative, in 100ns units.
            let due = -(delta * 10_000);
            let _ = SetWaitableTimer(timer, &due, 0, None, None, false);
            let handles = [timer];
            let _ = MsgWaitForMultipleObjectsEx(
                Some(&handles),
                u32::MAX, // INFINITE
                QS_ALLINPUT,
                MWMO_INPUTAVAILABLE,
            );
        } else {
            // Nothing is scheduled. Cancel the timer and block purely on the
            // message queue -- no deadline, no periodic wakeup, no frames.
            //
            // Waiting on the cancelled timer handle here would spin instead:
            // CancelWaitableTimer stops future firings but does not clear an
            // already-signalled state, so the wait returns immediately every
            // time. That single mistake made the idle state cost MORE than
            // walking (4.34% vs 3.57%).
            let _ = CancelWaitableTimer(timer);
            let _ = WaitMessage();
        }

        // Drain the message queue whatever woke us.
        let mut msg = MSG::default();
        while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
            if msg.message == WM_QUIT {
                if talk_registered {
                    let _ = UnregisterHotKey(None, HOTKEY_TALK);
                }
                if panel_registered {
                    let _ = UnregisterHotKey(None, HOTKEY_PANEL);
                }
                let _ = RevokeDragDrop(hit);
                let _ = CloseHandle(timer);
                OleUninitialize();
                return Ok(());
            }
            if msg.message == WM_HOTKEY {
                match msg.wParam.0 as i32 {
                    HOTKEY_TALK if !talking => {
                        talking = true;
                        clocks.next_talk = now_ms() + TALK_POLL_MS;
                        shared.emit(OverlayEvent::TalkPressed);
                    }
                    HOTKEY_PANEL => shared.emit(OverlayEvent::PanelToggled),
                    _ => {}
                }
            }
            if msg.message == WM_SETVISIBLE {
                let show = msg.wParam.0 != 0;
                let _ = ShowWindow(visual, if show { SW_SHOWNOACTIVATE } else { SW_HIDE });
                let _ = ShowWindow(hit, if show { SW_SHOWNOACTIVATE } else { SW_HIDE });
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        let t = now_ms();
        let mut need_present = false;
        let mut need_move = false;

        // --- talk clock -------------------------------------------------------
        // Only the letter is checked, not the modifiers: releasing Shift a
        // moment before D is a normal way to let go of a chord, and cutting the
        // recording short there would clip the last word of the request.
        if talking && t >= clocks.next_talk {
            clocks.next_talk = t + TALK_POLL_MS;
            if GetAsyncKeyState(VK_D.0 as i32) as u16 & 0x8000 == 0 {
                talking = false;
                shared.emit(OverlayEvent::TalkReleased);
            }
        }

        // --- animation clock ------------------------------------------------
        // A clip and a walk cycle share this one clock deliberately: there is a
        // single animation clock in this program and a fetch does not get a
        // second one.
        let clip_end = shared.clip_end.load(Ordering::Acquire);
        if clip_end >= 0 {
            if t >= clocks.next_anim {
                let f = shared.frame.load(Ordering::Acquire) as i32;
                let period = shared.clip_period.load(Ordering::Acquire).max(1) as i64;
                if f >= clip_end {
                    if shared.clip_loop.load(Ordering::Acquire) {
                        // Round again. A thinking clip runs for as long as the
                        // question is open, which is however long the user takes.
                        shared.frame.store(
                            shared.clip_start.load(Ordering::Acquire) as u32,
                            Ordering::Release,
                        );
                        clocks.next_anim = next_due(clocks.next_anim, t, period);
                        need_present = true;
                    } else {
                        // Done. Hold the last frame -- a sleeping cat stays
                        // curled up, and a returning cat keeps hold of the file.
                        shared.clip_end.store(-1, Ordering::Release);
                        if shared.clip_reports.swap(false, Ordering::AcqRel) {
                            // `ReachedTarget` is what the delivery is already
                            // waiting for, so the frames drive the state machine
                            // without the state machine knowing about frames.
                            shared.emit(OverlayEvent::ReachedTarget {
                                x: shared.x.load(Ordering::Acquire),
                            });
                        }
                    }
                } else {
                    shared.frame.store(f as u32 + 1, Ordering::Release);
                    clocks.next_anim = next_due(clocks.next_anim, t, period);
                    need_present = true;
                }
            }
        } else if animating && t >= clocks.next_anim {
            // Cycling the whole flat frame list is right for a bank loaded
            // without a manifest, which is one walk cycle and nothing else.
            // With clips that list is every clip end to end, so stepping
            // through it walks out of one clip and into the next -- the cat
            // would change pose and apparent size on a frame boundary. A clip
            // bank holds its pose here and lets the clip do the animating.
            if bank.clips.is_empty() {
                let f = shared.frame.load(Ordering::Acquire);
                shared
                    .frame
                    .store((f + 1) % bank.len() as u32, Ordering::Release);
                need_present = true;
            }
            clocks.next_anim = next_due(clocks.next_anim, t, ANIM_PERIOD_MS);
        }

        // --- motion clock ---------------------------------------------------
        if moving && t >= clocks.next_move {
            let work = *shared.work.lock().unwrap();
            let max = work.x + work.w - w;
            let mut nx = shared.x.load(Ordering::Acquire);
            let mut d = shared.dir.load(Ordering::Acquire);
            let target = shared.move_target.load(Ordering::Acquire);

            if target != i32::MIN {
                // Walking to a target. Same clock, same step size -- there is
                // deliberately only one movement loop in this program.
                let goal = target.clamp(work.x, max);
                let delta = goal - nx;
                if delta.abs() <= WALK_SPEED {
                    nx = goal;
                    shared.move_target.store(i32::MIN, Ordering::Release);
                    shared.x.store(nx, Ordering::Release);
                    shared.emit(OverlayEvent::ReachedTarget { x: nx });
                } else {
                    d = delta.signum();
                    nx += d * WALK_SPEED;
                    shared.x.store(nx, Ordering::Release);
                    shared.dir.store(d, Ordering::Release);
                }
            } else {
                nx += d * WALK_SPEED;
                if nx <= work.x {
                    nx = work.x;
                    d = 1;
                }
                if nx >= max {
                    nx = max;
                    d = -1;
                }
                shared.x.store(nx, Ordering::Release);
                shared.dir.store(d, Ordering::Release);
            }
            clocks.next_move = next_due(clocks.next_move, t, MOVE_PERIOD_MS);
            need_move = true;
        }

        // Dragging moves the surfaces without any clock.
        if dragging {
            need_move = true;
        }

        let nx = shared.x.load(Ordering::Acquire);
        let ny = shared.y.load(Ordering::Acquire);
        if nx != x || ny != y {
            x = nx;
            y = ny;
            need_move = true;
            // The single place the pet's movement is announced. This branch is
            // "the position changed", whatever caused it -- a drag, the walk to
            // a delivery, or anything added later -- so anything that has to
            // stay with the cat hears about all of them from one event.
            shared.emit(OverlayEvent::Moved { x, y });
        }

        let frame = shared.frame.load(Ordering::Acquire) as usize;
        if need_present || shown != Some(frame) {
            // Pixel content changed: present both surfaces at the new frame.
            vis_surf.present(frame, x, y);
            hit_surf.present(frame, x, y);
            shown = Some(frame);
        } else if need_move {
            // Only the position changed. SetWindowPos is markedly cheaper than
            // re-presenting identical pixels.
            vis_surf.reposition(x, y);
            hit_surf.reposition(x, y);
        }
    }
}

/// Bake a soft radial glow behind the sprite, once, at load time.
fn bake_glow(src: &[u8], w: i32, h: i32) -> Vec<u8> {
    let mut out = src.to_vec();
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let radius = (w.min(h) as f32) * 0.75;
    for py in 0..h {
        for px in 0..w {
            let i = ((py * w + px) * 4) as usize;
            if out[i + 3] != 0 {
                continue; // never dim the artwork itself
            }
            let dx = px as f32 - cx;
            let dy = py as f32 - cy;
            let d = (dx * dx + dy * dy).sqrt();
            if d >= radius {
                continue;
            }
            let a = ((1.0 - d / radius).powf(2.2) * 60.0) as u32;
            if a == 0 {
                continue;
            }
            // Premultiplied, matching the sprite's format.
            out[i] = (120 * a / 255) as u8;
            out[i + 1] = (220 * a / 255) as u8;
            out[i + 2] = (90 * a / 255) as u8;
            out[i + 3] = a as u8;
        }
    }
    out
}

// ---------------------------------------------------------------- Overlay

impl Overlay for WindowsOverlay {
    fn work_area(&self) -> Result<Rect> {
        unsafe {
            let mut r = RECT::default();
            SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                Some(&mut r as *mut RECT as *mut _),
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
            )?;
            Ok(Rect {
                x: r.left,
                y: r.top,
                w: r.right - r.left,
                h: r.bottom - r.top,
            })
        }
    }

    fn start(&self, bank: Arc<SpriteBank>, sink: EventSink) -> Result<()> {
        let work = self.work_area()?;
        eprintln!(
            "[start] work area {},{} {}x{}  sprite {}x{}",
            work.x, work.y, work.w, work.h, bank.w, bank.h
        );
        *self.shared.work.lock().unwrap() = work;
        self.shared
            .x
            .store(work.x + work.w / 2 - bank.w / 2, Ordering::Release);
        self.shared
            .y
            .store(work.y + work.h - bank.h - 8, Ordering::Release);
        *self.shared.bank.write().unwrap() = Some(bank.clone());
        *self.shared.sink.write().unwrap() = Some(sink);

        let effects = std::env::var("DIGIPET_EFFECTS")
            .map(|v| v == "1")
            .unwrap_or(false);
        let shared = self.shared.clone();
        let (tx, rx) = std::sync::mpsc::channel::<Result<()>>();

        std::thread::Builder::new()
            .name("digipet-pet".into())
            .spawn(move || unsafe {
                match pet_thread_init(&shared, &bank) {
                    Ok(()) => {}
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                }
                let _ = tx.send(Ok(()));
                if let Err(e) = pet_thread(shared, bank, effects) {
                    eprintln!("pet thread exited: {e}");
                }
            })
            .map_err(|e| PlatformError::Other(format!("spawn pet thread: {e}")))?;

        rx.recv()
            .map_err(|e| PlatformError::Other(format!("pet thread died: {e}")))?
    }

    fn set_state(&self, state: PetState) -> Result<()> {
        self.shared.state.request(state);
        wake(&self.shared);
        Ok(())
    }

    fn requested_state(&self) -> PetState {
        self.shared.state.requested()
    }

    fn suspend(&self) -> Result<()> {
        // Order matters: go quiet first, then hide. Hiding a still-animating
        // pet would leave one last frame scheduled against hidden windows.
        self.shared.state.suspend();
        wake(&self.shared);
        self.set_visible(false)
    }

    fn resume(&self) -> Result<()> {
        self.shared.state.resume();
        self.set_visible(true)?;
        wake(&self.shared);
        Ok(())
    }

    fn position(&self) -> (i32, i32) {
        (
            self.shared.x.load(Ordering::Acquire),
            self.shared.y.load(Ordering::Acquire),
        )
    }

    fn set_visible(&self, visible: bool) -> Result<()> {
        let tid = self.shared.thread_id.load(Ordering::Acquire);
        if tid != 0 {
            unsafe {
                let _ = PostThreadMessageW(tid, WM_SETVISIBLE, WPARAM(visible as usize), LPARAM(0));
            }
        }
        Ok(())
    }

    fn make_visual_click_through(&self, _visual: RawWindow) -> Result<()> {
        // Nothing to do: the visual surface is created WS_EX_TRANSPARENT and
        // there is no webview in the render path any more.
        Ok(())
    }

    fn move_to_trash(&self, path: &Path) -> Result<()> {
        // IFileOperation with FOFX_RECYCLEONDELETE, deliberately NOT
        // SHFileOperation with FOF_ALLOWUNDO: the latter silently falls back to
        // a permanent delete when an item cannot be recycled (too large for the
        // bin, a network path, a volume with no bin). FOFX_EARLYFAILURE makes it
        // fail loudly instead, which is what we want when the whole point is
        // "never permanently delete".
        unsafe {
            let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
            let op: IFileOperation = CoCreateInstance(&FileOperation, None, CLSCTX_ALL)?;
            op.SetOperationFlags(
                FOFX_RECYCLEONDELETE | FOFX_EARLYFAILURE | FOF_NOCONFIRMATION | FOF_SILENT,
            )?;
            let wide: Vec<u16> = path
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let item: IShellItem = SHCreateItemFromParsingName(PCWSTR(wide.as_ptr()), None)?;
            op.DeleteItem(&item, None)?;
            op.PerformOperations()?;
            if op.GetAnyOperationsAborted()?.as_bool() {
                return Err(PlatformError::Other(
                    "the recycle operation was aborted".into(),
                ));
            }
        }
        Ok(())
    }

    fn confirm(&self, title: &str, body: &str) -> Result<bool> {
        let t: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
        let b: Vec<u16> = body.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            // No owner window: the visual surface is click-through and must not
            // own a modal. Any interactive UI in this app has to be a real
            // native window for the same reason.
            let r = MessageBoxW(
                None,
                PCWSTR(b.as_ptr()),
                PCWSTR(t.as_ptr()),
                MB_YESNO | MB_ICONWARNING | MB_TOPMOST | MB_SETFOREGROUND,
            );
            Ok(r == IDYES)
        }
    }

    fn play_clip(&self, name: &str) -> Result<()> {
        let Some((clip, period, repeats)) = self.shared.bank.read().ok().and_then(|b| {
            b.as_ref()
                .and_then(|b| b.clip(name).map(|c| (c, b.period_ms(name), b.loops(name))))
        }) else {
            // Art can be missing or renamed. A cat that will not run because it
            // has no yawn is worse than one that simply sits there.
            return Ok(());
        };

        self.shared
            .frame
            .store(clip.start as u32, Ordering::Release);
        self.shared
            .clip_start
            .store(clip.start as i32, Ordering::Release);
        self.shared
            .clip_period
            .store(period as i32, Ordering::Release);
        self.shared.clip_loop.store(repeats, Ordering::Release);
        // Only the fetch answers to the delivery; everything else is just how
        // the cat looks while something is going on.
        self.shared.clip_reports.store(false, Ordering::Release);
        self.shared.clip_leg.store(0, Ordering::Release);
        self.shared.clip_end.store(
            if clip.len > 1 {
                (clip.start + clip.len - 1) as i32
            } else {
                // A single frame is a pose, not an animation: show it and stop.
                -1
            },
            Ordering::Release,
        );
        wake(&self.shared);
        Ok(())
    }

    fn set_move_target(&self, x: Option<i32>) -> Result<()> {
        // When a fetch clip is loaded, a delivery's "go there" becomes "play
        // the next leg". The drawings already show the cat crossing to the
        // portal and coming back, so the window must not also slide across the
        // screen -- and the clip's end emits the same `ReachedTarget` the
        // delivery is waiting for, which is why none of the delivery state
        // machine needs to know any of this happened.
        //
        // The platform owns position and animation; choosing between walking
        // and playing is exactly that choice.
        if let Some(clip) = self.fetch_clip() {
            if x.is_some() {
                let leg = self.shared.clip_leg.load(Ordering::Acquire).max(0) as usize;
                let (from, to) = clip.leg(leg.min(clip.legs() - 1));
                self.shared.frame.store(from as u32, Ordering::Release);
                self.shared.clip_start.store(from as i32, Ordering::Release);
                self.shared
                    .clip_period
                    .store(self.clip_period_ms("fetch") as i32, Ordering::Release);
                self.shared.clip_loop.store(false, Ordering::Release);
                self.shared.clip_reports.store(true, Ordering::Release);
                // Stop on the leg's last frame, not past it.
                self.shared
                    .clip_end
                    .store(to.saturating_sub(1) as i32, Ordering::Release);
                self.shared
                    .clip_leg
                    .store(leg as i32 + 1, Ordering::Release);
                self.shared.move_target.store(i32::MIN, Ordering::Release);
                wake(&self.shared);
                return Ok(());
            }
            // Target cleared: the delivery is over. Back to sitting.
            self.shared.clip_end.store(-1, Ordering::Release);
            self.shared.clip_leg.store(0, Ordering::Release);
            self.shared.clip_reports.store(false, Ordering::Release);
            self.shared.clip_loop.store(false, Ordering::Release);
            if let Some(rest) = self.rest_start() {
                self.shared.frame.store(rest, Ordering::Release);
            }
            self.shared.move_target.store(i32::MIN, Ordering::Release);
            wake(&self.shared);
            return Ok(());
        }

        self.shared
            .move_target
            .store(x.unwrap_or(i32::MIN), Ordering::Release);
        // Walking is what runs the motion clock; a target is meaningless
        // without it.
        if x.is_some() {
            self.shared.state.request(PetState::Walking);
        }
        wake(&self.shared);
        Ok(())
    }

    fn set_portal(&self, x: Option<i32>) -> Result<()> {
        self.shared
            .portal_x
            .store(x.unwrap_or(i32::MIN), Ordering::Release);
        Ok(())
    }

    fn portal_position(&self) -> Option<i32> {
        let v = self.shared.portal_x.load(Ordering::Acquire);
        (v != i32::MIN).then_some(v)
    }

    fn foreground_is_fullscreen(&self) -> Result<bool> {
        unsafe {
            // The shell's own answer to "is the user in something that should
            // not be interrupted", covering exclusive D3D and presentation mode
            // without geometry guessing.
            if let Ok(state) = SHQueryUserNotificationState() {
                match state {
                    QUNS_RUNNING_D3D_FULL_SCREEN | QUNS_PRESENTATION_MODE => return Ok(true),
                    _ => {}
                }
            }
            let fg = GetForegroundWindow();
            if fg.0.is_null() {
                return Ok(false);
            }
            let mut cls = [0u16; 128];
            let n = GetClassNameW(fg, &mut cls);
            let name = String::from_utf16_lossy(&cls[..n as usize]);
            // Several shell surfaces are full-monitor borderless windows that
            // take the foreground for a moment during ordinary use. Alt+Tab and
            // Task View both host XamlExplorerHostIslandWindow, which is
            // exactly monitor-sized -- so a pure geometry test reported
            // "fullscreen game" on every window switch and the pet blinked out.
            const SHELL_CLASSES: [&str; 10] = [
                "DigipetHitSurface",
                "DigipetVisualSurface",
                "Progman",
                "WorkerW",
                "XamlExplorerHostIslandWindow",
                "MultitaskingViewFrame",
                "ForegroundStaging",
                "Shell_TrayWnd",
                "Shell_SecondaryTrayWnd",
                "TaskListThumbnailWnd",
            ];
            if SHELL_CLASSES.contains(&name.as_str()) {
                return Ok(false);
            }
            // A MAXIMISED window is not fullscreen, and must be excluded
            // explicitly rather than by geometry: Windows gives it an invisible
            // resize border, so its window rect *overhangs* the monitor
            // (measured: -9,-9 to 1929,1089 on a 1920x1080 display). A naive
            // "covers the monitor" test is true for every maximised window.
            if IsZoomed(fg).as_bool() {
                return Ok(false);
            }
            let mut wr = RECT::default();
            if GetWindowRect(fg, &mut wr).is_err() {
                return Ok(false);
            }
            let mon = MonitorFromWindow(fg, MONITOR_DEFAULTTONEAREST);
            let mut mi = MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            if !GetMonitorInfoW(mon, &mut mi).as_bool() {
                return Ok(false);
            }
            let m = mi.rcMonitor;
            Ok(
                wr.left == m.left
                    && wr.top == m.top
                    && wr.right == m.right
                    && wr.bottom == m.bottom,
            )
        }
    }
}

/// Validation that must happen before the thread reports success.
unsafe fn pet_thread_init(_shared: &Arc<Shared>, bank: &Arc<SpriteBank>) -> Result<()> {
    if bank.frames.is_empty() {
        return Err(PlatformError::Other("sprite bank is empty".into()));
    }
    Ok(())
}

use std::os::windows::ffi::OsStrExt;

#[cfg(test)]
mod timing_tests {
    use super::next_due;

    /// A clip runs at its true rate even though every wake is late.
    ///
    /// This is the regression that matters. Waking is never exact -- the timer
    /// resolution, the scheduler and the compositor each add a little -- and
    /// scheduling the next frame from the wake time banks that lateness into
    /// every frame after it. Over a nineteen-frame fetch a few milliseconds per
    /// frame is the difference between the cat arriving with the file and the
    /// delivery waiting on it.
    #[test]
    fn lateness_does_not_accumulate() {
        let period = 100;
        let mut due = 0;
        let mut fired = Vec::new();
        // Every wake is 7ms late, as a loaded machine's would be.
        for _ in 0..19 {
            let woke = due + 7;
            fired.push(due);
            due = next_due(due, woke, period);
        }
        assert_eq!(fired[18], 1800, "19 frames at 100ms must span 1800ms");
        // Advancing from the wake time instead would have drifted 7ms a frame.
        let drifted: i64 = 18 * (period + 7);
        assert_eq!(drifted, 1926);
    }

    /// An early frame pays back a late one.
    #[test]
    fn a_late_frame_is_made_up_by_the_next() {
        assert_eq!(next_due(1000, 1040, 100), 1100);
        assert_eq!(next_due(1100, 1102, 100), 1200);
    }

    /// After a real stall the missed frames are dropped, not replayed.
    ///
    /// The machine sleeping, or a fullscreen game taking the GPU, leaves the
    /// deadline far in the past. Catching up would flush the rest of the clip
    /// in one pass of the loop, which reads as the cat teleporting.
    #[test]
    fn a_long_stall_resyncs_instead_of_bursting() {
        assert_eq!(next_due(1000, 9000, 100), 9100);
    }

    /// The boundary between making up time and giving up on it.
    ///
    /// One missed frame is caught up: the deadline is kept even though it is
    /// already past, so the loop fires it immediately and the clip is back on
    /// schedule. Two or more missed frames is a stall rather than a hiccup, and
    /// is resynced instead -- catching up on those would show as a burst.
    #[test]
    fn one_missed_frame_is_caught_up_and_two_are_not() {
        // A frame and a half behind: the 1100 deadline is kept and fires at once.
        assert_eq!(next_due(1000, 1150, 100), 1100);
        // Two frames behind: start again from now.
        assert_eq!(next_due(1000, 1200, 100), 1300);
    }

    /// The clock never runs backwards, whatever the wall clock does.
    #[test]
    fn the_clock_is_monotonic() {
        let a = super::now_ms();
        let b = super::now_ms();
        assert!(b >= a, "{b} < {a}");
        assert!(a >= 0, "elapsed time cannot be negative");
    }
}

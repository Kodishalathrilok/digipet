//! P0 -- standalone Win32 probe for the digipet overlay spike.
//!
//! No Tauri, no WebView2. This exists to answer one question before any real
//! code is written:
//!
//!   Can an always-on-top, click-through overlay receive OLE file drops from
//!   Windows Explorer, and if so by which mechanism?
//!
//! Four strategies, selected by argv[1]:
//!
//!   t   WS_EX_TRANSPARENT toggled from a cursor-position poll against the
//!       sprite alpha mask. Faithful stand-in for a Tauri/WebView2 window:
//!       the window hit-tests over its whole rect unless the style says
//!       otherwise. Optional drag-halo via --halo.
//!
//!   r   SetWindowRgn clipping the window to the dragon silhouette.
//!       Hit-testing done by the OS; no polling. Clips rendering too.
//!
//!   a   Per-pixel-alpha layered window. Windows hit-tests fully transparent
//!       pixels as click-through automatically -- no polling, no region.
//!
//!   r3  Split architecture: an unclipped, permanently click-through visual
//!       window, plus a small invisible per-pixel-alpha window that owns
//!       hit-testing and the drop target. This is the variant that leaves
//!       room for fire/glow/shadow to render outside the silhouette.
//!
//! Flags:  --still  freeze the walk animation (isolates hit-test CPU cost)
//!         --halo   variant t only: inflate the hit region during a drag
//!         --hz=N   poll rate for variant t (default 60)

mod droptarget;
mod sprite;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::{w, Result, PCWSTR};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Ole::{IDropTarget, OleInitialize, RegisterDragDrop, RevokeDragDrop};
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, SetCapture, VK_ESCAPE};
use windows::Win32::UI::WindowsAndMessaging::*;

use droptarget::{DragonDropTarget, DropShared};
use sprite::Sprite;

// ---------------------------------------------------------------- logging

static LOG_FILE: OnceLock<Mutex<std::fs::File>> = OnceLock::new();
static START: OnceLock<std::time::Instant> = OnceLock::new();

pub fn log(msg: &str) {
    use std::io::Write;
    let t = START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64();
    let line = format!("[{t:8.3}] {msg}");
    println!("{line}");
    if let Some(f) = LOG_FILE.get() {
        let _ = writeln!(f.lock().unwrap(), "{line}");
    }
}

// ---------------------------------------------------------------- variants

#[derive(Clone, Copy, PartialEq, Debug)]
enum Variant {
    Toggle, // t
    Region, // r
    Alpha,  // a
    Split,  // r3
}

struct Config {
    variant: Variant,
    still: bool,
    halo: bool,
    hz: u32,
}

// ---------------------------------------------------------------- app state

struct App {
    cfg: Config,
    work: RECT,
    sprite: Sprite,
    /// Sprite top-left in screen coordinates.
    x: f32,
    y: f32,
    dir: f32,
    /// Variant t bookkeeping: is WS_EX_TRANSPARENT currently set?
    click_through: bool,
    dragging: bool,
    drag_dx: i32,
    drag_dy: i32,
    flash_until: Option<std::time::Instant>,
    hwnd_visual: HWND,
    hwnd_hit: HWND,
    shared: Arc<DropShared>,
    polls: Arc<AtomicU64>,
    style_flips: u64,
}

// HWND is a raw pointer, so App is not automatically Send. Every touch of APP
// happens on the single STA thread that created the windows: the message loop,
// the timers, and the IDropTarget callbacks (which OLE marshals back to the
// thread that called RegisterDragDrop). The Mutex is there to satisfy the type
// system and to make the try_lock in hit_test_screen well-defined, not because
// there is real cross-thread contention.
unsafe impl Send for App {}

static APP: OnceLock<Mutex<App>> = OnceLock::new();
static QUIT: AtomicBool = AtomicBool::new(false);

const TIMER_ANIM: usize = 1;
const TIMER_POLL: usize = 2;
const HALO: i32 = 96;

fn main() -> Result<()> {
    START.get_or_init(std::time::Instant::now);

    let args: Vec<String> = std::env::args().skip(1).collect();
    let variant = match args.first().map(|s| s.as_str()) {
        Some("t") => Variant::Toggle,
        Some("r") => Variant::Region,
        Some("a") => Variant::Alpha,
        Some("r3") => Variant::Split,
        other => {
            eprintln!("usage: probe-p0 <t|r|a|r3> [--still] [--halo] [--hz=N]");
            eprintln!("got: {other:?}");
            std::process::exit(2);
        }
    };
    let cfg = Config {
        variant,
        still: args.iter().any(|a| a == "--still"),
        halo: args.iter().any(|a| a == "--halo"),
        hz: args
            .iter()
            .find_map(|a| a.strip_prefix("--hz="))
            .and_then(|v| v.parse().ok())
            .unwrap_or(60),
    };

    let logname = format!("p0-{:?}-{}.log", cfg.variant, std::process::id());
    if let Ok(f) = std::fs::File::create(&logname) {
        let _ = LOG_FILE.set(Mutex::new(f));
    }
    log(&format!(
        "P0 start: variant={:?} still={} halo={} hz={} pid={}",
        cfg.variant,
        cfg.still,
        cfg.halo,
        cfg.hz,
        std::process::id()
    ));

    unsafe {
        // Per-monitor v2, so the 125%/150% scaling tests are meaningful:
        // everything below is in physical pixels, unscaled by Windows.
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

        // OLE, not merely COM: RegisterDragDrop requires OleInitialize on this
        // thread. A plain CoInitializeEx is not sufficient.
        OleInitialize(None)?;

        let work = work_area();
        log(&format!(
            "work area: {},{} {}x{}",
            work.left,
            work.top,
            work.right - work.left,
            work.bottom - work.top
        ));

        let sprite = Sprite::build(false);
        let start_x = (work.left + work.right) as f32 / 2.0 - sprite.w as f32 / 2.0;
        let start_y = work.bottom as f32 - sprite.h as f32 - 8.0;

        register_classes();
        let (hwnd_visual, hwnd_hit) = create_windows(&cfg, &work, &sprite)?;

        let shared = Arc::new(DropShared {
            drag_active: AtomicBool::new(false),
            flash: AtomicBool::new(false),
            last_pt: Mutex::new((0, 0)),
            hit_test: Box::new(hit_test_screen),
        });

        let app = App {
            cfg,
            work,
            sprite,
            x: start_x,
            y: start_y,
            dir: 1.0,
            click_through: true,
            dragging: false,
            drag_dx: 0,
            drag_dy: 0,
            flash_until: None,
            hwnd_visual,
            hwnd_hit,
            shared: shared.clone(),
            polls: Arc::new(AtomicU64::new(0)),
            style_flips: 0,
        };
        let variant = app.cfg.variant;
        let hz = app.cfg.hz;
        let _ = APP.set(Mutex::new(app));

        // Register the drop target on whichever window actually hit-tests.
        let target_hwnd = if variant == Variant::Split {
            hwnd_hit
        } else {
            hwnd_visual
        };
        let dt: IDropTarget = DragonDropTarget::new(target_hwnd, shared).into();
        match RegisterDragDrop(target_hwnd, &dt) {
            Ok(()) => log(&format!("RegisterDragDrop OK on hwnd {:?}", target_hwnd.0)),
            Err(e) => {
                log(&format!("RegisterDragDrop FAILED: {e:?}"));
                log("  CO_E_NOTINITIALIZED here would mean OleInitialize did not take");
            }
        }

        redraw();
        sync_hit_shape();
        dump_pos();

        SetTimer(Some(hwnd_visual), TIMER_ANIM, 16, None);
        if variant == Variant::Toggle {
            let period = (1000 / hz.max(1)).max(1);
            SetTimer(Some(hwnd_visual), TIMER_POLL, period, None);
            log(&format!("poll timer: {hz} Hz ({period} ms)"));
        }

        log("--- ready. drag files from Explorer onto the dragon. Esc to quit. ---");

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if QUIT.load(Ordering::SeqCst) {
                break;
            }
        }

        let _ = RevokeDragDrop(target_hwnd);
        report();
    }
    Ok(())
}

// ---------------------------------------------------------------- win setup

unsafe fn work_area() -> RECT {
    let mut r = RECT::default();
    let _ = SystemParametersInfoW(
        SPI_GETWORKAREA,
        0,
        Some(&mut r as *mut RECT as *mut _),
        SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
    );
    r
}

const CLASS_VISUAL: PCWSTR = w!("DigipetP0Visual");
const CLASS_HIT: PCWSTR = w!("DigipetP0Hit");

unsafe fn register_classes() {
    let hinst = GetModuleHandleW(None).unwrap();
    for name in [CLASS_VISUAL, CLASS_HIT] {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(wndproc),
            hInstance: hinst.into(),
            lpszClassName: name,
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            ..Default::default()
        };
        RegisterClassExW(&wc);
    }
}

unsafe fn create_windows(cfg: &Config, work: &RECT, sp: &Sprite) -> Result<(HWND, HWND)> {
    let hinst = GetModuleHandleW(None).unwrap();
    let w = work.right - work.left;
    let h = work.bottom - work.top;

    // WS_EX_NOACTIVATE keeps the overlay from stealing focus from whatever the
    // user is actually working in -- essential for something that sits on top
    // all day. WS_EX_TOOLWINDOW keeps it out of Alt+Tab.
    let mut ex = WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
    if cfg.variant == Variant::Split {
        // In the split architecture the visual layer never hit-tests at all.
        ex |= WS_EX_TRANSPARENT;
    }

    let visual = CreateWindowExW(
        ex,
        CLASS_VISUAL,
        w!("digipet P0 visual"),
        WS_POPUP,
        work.left,
        work.top,
        w,
        h,
        None,
        None,
        Some(hinst.into()),
        None,
    )?;

    let hit = if cfg.variant == Variant::Split {
        // Small, invisible, per-pixel-alpha window. Alpha=1 on the silhouette
        // makes it opaque to the mouse -- and therefore to WindowFromPoint and
        // to OLE -- while being imperceptible on screen.
        let hw = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            CLASS_HIT,
            w!("digipet P0 hit"),
            WS_POPUP,
            0,
            0,
            sp.w,
            sp.h,
            None,
            None,
            Some(hinst.into()),
            None,
        )?;
        let _ = ShowWindow(hw, SW_SHOWNOACTIVATE);
        hw
    } else {
        HWND::default()
    };

    let _ = ShowWindow(visual, SW_SHOWNOACTIVATE);
    Ok((visual, hit))
}

// ---------------------------------------------------------------- rendering

/// Push a premultiplied BGRA buffer to a layered window.
unsafe fn blit_layered(hwnd: HWND, buf: &[u8], w: i32, h: i32, x: i32, y: i32) {
    let screen = GetDC(None);
    let mem = CreateCompatibleDC(Some(screen));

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

    let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
    let dib = match CreateDIBSection(Some(mem), &bmi, DIB_RGB_COLORS, &mut bits, None, 0) {
        Ok(d) => d,
        Err(e) => {
            log(&format!("CreateDIBSection FAILED {w}x{h}: {e:?}"));
            let _ = DeleteDC(mem);
            ReleaseDC(None, screen);
            return;
        }
    };
    if !bits.is_null() {
        std::ptr::copy_nonoverlapping(buf.as_ptr(), bits as *mut u8, buf.len());
    } else {
        log("CreateDIBSection returned a null bits pointer");
    }
    let old = SelectObject(mem, dib.into());

    let mut pos = POINT { x, y };
    let mut size = SIZE { cx: w, cy: h };
    let mut src = POINT { x: 0, y: 0 };
    let blend = BLENDFUNCTION {
        BlendOp: AC_SRC_OVER as u8,
        BlendFlags: 0,
        SourceConstantAlpha: 255,
        AlphaFormat: AC_SRC_ALPHA as u8,
    };

    let ulw = UpdateLayeredWindow(
        hwnd,
        Some(screen),
        Some(&mut pos),
        Some(&mut size),
        Some(mem),
        Some(&mut src),
        COLORREF(0),
        Some(&blend),
        ULW_ALPHA,
    );
    // Only complain once per failure streak; a broken layered surface means an
    // invisible AND un-hit-testable window, which looks exactly like
    // "click-through is working" if you are not watching for it.
    if let Err(e) = ulw {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            log(&format!("UpdateLayeredWindow FAILED on {:?}: {e:?}", hwnd.0));
        }
    }

    SelectObject(mem, old);
    let _ = DeleteObject(dib.into());
    let _ = DeleteDC(mem);
    ReleaseDC(None, screen);
}

/// Compose and present the current frame.
fn redraw() {
    let (hv, buf, ww, wh, wl, wt) = {
        let mut app = APP.get().unwrap().lock().unwrap();
        let variant = app.cfg.variant;

        let flashing = app
            .flash_until
            .map(|t| std::time::Instant::now() < t)
            .unwrap_or(false);
        let (r, g, b) = if flashing {
            (255, 196, 64)
        } else {
            (74, 168, 120)
        };
        app.sprite.recolour(r, g, b);

        let (sx, sy) = (app.x as i32, app.y as i32);
        let (sw, sh) = (app.sprite.w, app.sprite.h);

        // Variants t and r need the window to hit-test over its whole rect, the
        // way a WebView2 transparent window does, so the "empty" background is
        // written with alpha=1 rather than 0. Variants a and r3 want a true
        // alpha of 0 -- that is exactly what buys them free per-pixel
        // hit-testing from the window manager.
        let bg_alpha: u8 = match variant {
            Variant::Toggle | Variant::Region => 1,
            Variant::Alpha | Variant::Split => 0,
        };

        let ww = app.work.right - app.work.left;
        let wh = app.work.bottom - app.work.top;
        let mut buf = vec![0u8; (ww * wh * 4) as usize];
        if bg_alpha != 0 {
            for i in 0..(ww * wh) as usize {
                buf[i * 4 + 3] = bg_alpha;
            }
        }

        let ox = sx - app.work.left;
        let oy = sy - app.work.top;
        for row in 0..sh {
            let dy = oy + row;
            if dy < 0 || dy >= wh {
                continue;
            }
            for col in 0..sw {
                let dx = ox + col;
                if dx < 0 || dx >= ww {
                    continue;
                }
                let s = ((row * sw + col) * 4) as usize;
                if app.sprite.bgra[s + 3] == 0 {
                    continue;
                }
                let d = ((dy * ww + dx) * 4) as usize;
                buf[d..d + 4].copy_from_slice(&app.sprite.bgra[s..s + 4]);
            }
        }

        (app.hwnd_visual, buf, ww, wh, app.work.left, app.work.top)
    };

    unsafe { blit_layered(hv, &buf, ww, wh, wl, wt) };
}

/// Keep the hit surface aligned with where the dragon is drawn.
fn sync_hit_shape() {
    let variant = APP.get().unwrap().lock().unwrap().cfg.variant;
    match variant {
        Variant::Region => {
            let app = APP.get().unwrap().lock().unwrap();
            let rgn = build_silhouette_region(
                &app.sprite,
                app.x as i32 - app.work.left,
                app.y as i32 - app.work.top,
            );
            let hv = app.hwnd_visual;
            drop(app);
            unsafe {
                // SetWindowRgn takes ownership of the region.
                SetWindowRgn(hv, Some(rgn), true);
            }
        }
        Variant::Split => {
            let app = APP.get().unwrap().lock().unwrap();
            let ghost = app.sprite.ghost_bgra();
            let (x, y, w, h) = (app.x as i32, app.y as i32, app.sprite.w, app.sprite.h);
            let hh = app.hwnd_hit;
            drop(app);
            unsafe {
                blit_layered(hh, &ghost, w, h, x, y);
                // Keep the invisible hit window above the visual one.
                let _ = SetWindowPos(
                    hh,
                    Some(HWND_TOPMOST),
                    x,
                    y,
                    w,
                    h,
                    SWP_NOACTIVATE | SWP_NOREDRAW,
                );
            }
        }
        _ => {}
    }
}

/// Build an HRGN matching the sprite silhouette, as a union of horizontal runs.
/// Rebuilt per frame here for simplicity; a real implementation would cache one
/// region per animation frame and only OffsetRgn.
fn build_silhouette_region(sp: &Sprite, ox: i32, oy: i32) -> HRGN {
    unsafe {
        let total = CreateRectRgn(0, 0, 0, 0);
        for row in 0..sp.h {
            let mut col = 0;
            while col < sp.w {
                if sp.alpha[(row * sp.w + col) as usize] >= 128 {
                    let start = col;
                    while col < sp.w && sp.alpha[(row * sp.w + col) as usize] >= 128 {
                        col += 1;
                    }
                    let run = CreateRectRgn(ox + start, oy + row, ox + col, oy + row + 1);
                    CombineRgn(Some(total), Some(total), Some(run), RGN_OR);
                    let _ = DeleteObject(run.into());
                } else {
                    col += 1;
                }
            }
        }
        total
    }
}

// ---------------------------------------------------------------- hit test

/// Screen-space alpha hit test. Single source of truth, shared by the poll
/// loop, the drop target and the mouse handlers.
fn hit_test_screen(sx: i32, sy: i32) -> bool {
    let Some(m) = APP.get() else { return false };
    // try_lock: this is called from the OLE drag loop, and blocking there
    // would stall Explorer's drag.
    let Ok(app) = m.try_lock() else { return false };
    app.sprite.hit_local(sx - app.x as i32, sy - app.y as i32)
}

/// Variant t only: decide whether the window should be click-through now.
fn poll_click_through() {
    let mut app = APP.get().unwrap().lock().unwrap();
    app.polls.fetch_add(1, Ordering::Relaxed);

    let mut pt = POINT::default();
    unsafe {
        let _ = GetCursorPos(&mut pt);
    }

    let over_sprite = app.sprite.hit_local(pt.x - app.x as i32, pt.y - app.y as i32);

    // The halo exists to fix a timing problem, not a hit-testing one. OLE only
    // re-resolves the drop target on a mouse move, so if the window first
    // becomes solid at the exact moment the cursor touches a dragon pixel, a
    // fast drop can be released before OLE ever notices us.
    let drag = app.shared.drag_active.load(Ordering::SeqCst);
    let want_solid = (if drag && app.cfg.halo {
        let (x, y, w, h) = (app.x as i32, app.y as i32, app.sprite.w, app.sprite.h);
        pt.x >= x - HALO && pt.x < x + w + HALO && pt.y >= y - HALO && pt.y < y + h + HALO
    } else {
        over_sprite
    }) || app.dragging;

    if want_solid == app.click_through {
        let hwnd = app.hwnd_visual;
        app.click_through = !want_solid;
        app.style_flips += 1;
        let ct = app.click_through;
        drop(app);
        unsafe {
            let cur = GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32;
            let new = if ct {
                cur | WS_EX_TRANSPARENT.0
            } else {
                cur & !WS_EX_TRANSPARENT.0
            };
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, new as isize);
        }
    }
}

// ---------------------------------------------------------------- wndproc

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    match msg {
        WM_TIMER => {
            match wp.0 {
                TIMER_ANIM => tick(),
                TIMER_POLL => poll_click_through(),
                _ => {}
            }
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            let mut pt = POINT::default();
            let _ = GetCursorPos(&mut pt);
            let mut app = APP.get().unwrap().lock().unwrap();
            if app.sprite.hit_local(pt.x - app.x as i32, pt.y - app.y as i32) {
                app.dragging = true;
                app.drag_dx = pt.x - app.x as i32;
                app.drag_dy = pt.y - app.y as i32;
                drop(app);
                SetCapture(hwnd);
                log(&format!("click received on dragon at ({}, {})", pt.x, pt.y));
            } else {
                drop(app);
                log(&format!(
                    "click at ({}, {}) hit the window but NOT a solid pixel \
                     -- a correct alpha hit test would have let this through",
                    pt.x, pt.y
                ));
            }
            LRESULT(0)
        }
        WM_MOUSEMOVE => {
            let mut app = APP.get().unwrap().lock().unwrap();
            if app.dragging {
                let mut pt = POINT::default();
                let _ = GetCursorPos(&mut pt);
                app.x = (pt.x - app.drag_dx) as f32;
                app.y = (pt.y - app.drag_dy) as f32;
                drop(app);
                redraw();
                sync_hit_shape();
            }
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            let mut app = APP.get().unwrap().lock().unwrap();
            if app.dragging {
                app.dragging = false;
                drop(app);
                let _ = ReleaseCapture();
                log("drag released");
            }
            LRESULT(0)
        }
        WM_KEYDOWN if wp.0 == VK_ESCAPE.0 as usize => {
            QUIT.store(true, Ordering::SeqCst);
            PostQuitMessage(0);
            LRESULT(0)
        }
        WM_DESTROY => {
            QUIT.store(true, Ordering::SeqCst);
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

/// Animation + flash bookkeeping.
fn tick() {
    let (moved, flash) = {
        let mut app = APP.get().unwrap().lock().unwrap();

        let flash = app.shared.flash.swap(false, Ordering::SeqCst);
        if flash {
            app.flash_until =
                Some(std::time::Instant::now() + std::time::Duration::from_millis(600));
        }

        let mut moved = flash;
        if !app.cfg.still && !app.dragging {
            let speed = 1.6;
            app.x += app.dir * speed;
            if app.x < app.work.left as f32 {
                app.x = app.work.left as f32;
                app.dir = 1.0;
            }
            let max = (app.work.right - app.sprite.w) as f32;
            if app.x > max {
                app.x = max;
                app.dir = -1.0;
            }
            moved = true;
        }
        if app
            .flash_until
            .map(|t| std::time::Instant::now() >= t)
            .unwrap_or(false)
        {
            app.flash_until = None;
            moved = true;
        }
        (moved, flash)
    };

    if flash {
        log("*** flash: drop accepted ***");
    }
    if moved {
        redraw();
        sync_hit_shape();
    }
}

/// Publish the sprite rect so the external test harnesses know where to aim.
/// Written to a fixed path next to the exe's working directory.
fn dump_pos() {
    let app = APP.get().unwrap().lock().unwrap();
    let _ = std::fs::write(
        "p0-pos.txt",
        format!(
            "{} {} {} {}\n",
            app.x as i32, app.y as i32, app.sprite.w, app.sprite.h
        ),
    );
}

fn report() {
    let app = APP.get().unwrap().lock().unwrap();
    let secs = START.get().unwrap().elapsed().as_secs_f64();
    log("--- P0 summary ---");
    log(&format!("variant      : {:?}", app.cfg.variant));
    log(&format!("runtime      : {secs:.1}s"));
    log(&format!("cursor polls : {}", app.polls.load(Ordering::Relaxed)));
    log(&format!("style flips  : {}", app.style_flips));
}

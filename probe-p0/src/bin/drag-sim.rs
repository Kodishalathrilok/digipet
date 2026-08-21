//! Synthetic OLE drag source, for testing item 3 reproducibly.
//!
//! Why this exists: the kill criterion for item 3 is "19 of 20 fast drops
//! land on the dragon". Twenty hand-performed drags are neither repeatable
//! nor precisely timed, and the failure mode we most need to catch -- a drop
//! released so fast that OLE never re-resolves the drop target -- depends
//! entirely on timing. So we drive a real DoDragDrop loop with injected
//! mouse input at a controlled speed.
//!
//! This is a genuine OLE drag: real DoDragDrop, real CF_HDROP data object,
//! real injected input. The target-resolution path (WindowFromPoint inside
//! DoDragDrop's modal loop) is identical to Explorer's. It is NOT a perfect
//! Explorer impersonation -- Explorer additionally supplies drag images via
//! IDragSourceHelper and implements IDropSourceNotify -- so results must be
//! confirmed at least once with a real Explorer drag.
//!
//! Usage:
//!   drag-sim --to=X,Y [--from=X,Y] [--steps=N] [--delay=MS] [--file=PATH]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use windows::core::{implement, Result, BOOL, HRESULT, PCWSTR};
use windows::Win32::Foundation::{HGLOBAL, HWND, POINT, S_OK};
use windows::Win32::System::Com::{
    IAdviseSink, IDataObject, IDataObject_Impl, IEnumFORMATETC, IEnumSTATDATA, DVASPECT_CONTENT,
    FORMATETC, STGMEDIUM, TYMED_HGLOBAL,
};
use windows::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
use windows::Win32::System::Ole::{
    DoDragDrop, IDropSource, IDropSource_Impl, OleInitialize, CF_HDROP, DROPEFFECT,
    DROPEFFECT_COPY, DROPEFFECT_NONE,
};
use windows::Win32::System::SystemServices::{MODIFIERKEYS_FLAGS, MK_LBUTTON};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    SendInput, INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MOVE, MOUSEINPUT,
};
use windows::Win32::UI::Shell::DROPFILES;
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::WindowsAndMessaging::*;

// ------------------------------------------------------------ data object

#[implement(IDataObject)]
struct FileDataObject {
    paths: Vec<String>,
}

/// Build an HGLOBAL holding a DROPFILES header followed by a double-null
/// terminated list of wide paths -- the CF_HDROP wire format.
fn make_hdrop(paths: &[String]) -> HGLOBAL {
    let mut chars: Vec<u16> = Vec::new();
    for p in paths {
        chars.extend(p.encode_utf16());
        chars.push(0);
    }
    chars.push(0); // list terminator

    let header = std::mem::size_of::<DROPFILES>();
    let bytes = header + chars.len() * 2;

    unsafe {
        let h = GlobalAlloc(GMEM_MOVEABLE, bytes).expect("GlobalAlloc failed");
        let base = GlobalLock(h) as *mut u8;
        std::ptr::write_bytes(base, 0, bytes);

        let df = base as *mut DROPFILES;
        (*df).pFiles = header as u32;
        (*df).pt = POINT { x: 0, y: 0 };
        (*df).fNC = BOOL(0);
        (*df).fWide = BOOL(1);

        std::ptr::copy_nonoverlapping(
            chars.as_ptr(),
            base.add(header) as *mut u16,
            chars.len(),
        );
        let _ = GlobalUnlock(h);
        h
    }
}

fn is_hdrop(f: *const FORMATETC) -> bool {
    unsafe {
        !f.is_null() && (*f).cfFormat == CF_HDROP.0 && ((*f).tymed & TYMED_HGLOBAL.0 as u32) != 0
    }
}

impl IDataObject_Impl for FileDataObject_Impl {
    fn GetData(&self, f: *const FORMATETC) -> Result<STGMEDIUM> {
        if !is_hdrop(f) {
            return Err(windows::Win32::Foundation::DV_E_FORMATETC.into());
        }
        let h = make_hdrop(&self.paths);
        let mut m = STGMEDIUM::default();
        m.tymed = TYMED_HGLOBAL.0 as u32;
        m.u.hGlobal = h;
        Ok(m)
    }

    fn GetDataHere(&self, _f: *const FORMATETC, _m: *mut STGMEDIUM) -> Result<()> {
        Err(windows::Win32::Foundation::E_NOTIMPL.into())
    }

    fn QueryGetData(&self, f: *const FORMATETC) -> HRESULT {
        if is_hdrop(f) {
            S_OK
        } else {
            windows::Win32::Foundation::DV_E_FORMATETC
        }
    }

    fn GetCanonicalFormatEtc(&self, _i: *const FORMATETC, _o: *mut FORMATETC) -> HRESULT {
        windows::Win32::Foundation::E_NOTIMPL
    }

    fn SetData(&self, _f: *const FORMATETC, _m: *const STGMEDIUM, _r: BOOL) -> Result<()> {
        Err(windows::Win32::Foundation::E_NOTIMPL.into())
    }

    fn EnumFormatEtc(&self, _d: u32) -> Result<IEnumFORMATETC> {
        Err(windows::Win32::Foundation::E_NOTIMPL.into())
    }

    fn DAdvise(
        &self,
        _f: *const FORMATETC,
        _a: u32,
        _s: windows::core::Ref<IAdviseSink>,
    ) -> Result<u32> {
        Err(windows::Win32::Foundation::OLE_E_ADVISENOTSUPPORTED.into())
    }

    fn DUnadvise(&self, _c: u32) -> Result<()> {
        Err(windows::Win32::Foundation::OLE_E_ADVISENOTSUPPORTED.into())
    }

    fn EnumDAdvise(&self) -> Result<IEnumSTATDATA> {
        Err(windows::Win32::Foundation::OLE_E_ADVISENOTSUPPORTED.into())
    }
}

// ------------------------------------------------------------ drop source

#[implement(IDropSource)]
struct SimDropSource {
    released: Arc<AtomicBool>,
    calls: Arc<std::sync::atomic::AtomicU64>,
    deadline: std::time::Instant,
}

impl IDropSource_Impl for SimDropSource_Impl {
    fn QueryContinueDrag(&self, escape: BOOL, keys: MODIFIERKEYS_FLAGS) -> HRESULT {
        let n = self.calls.fetch_add(1, Ordering::Relaxed);
        if n < 4 || n % 200 == 0 {
            eprintln!("  QueryContinueDrag #{n} escape={} keys={:#x}", escape.as_bool(), keys.0);
        }
        if escape.as_bool() {
            return windows::Win32::Foundation::DRAGDROP_S_CANCEL;
        }
        // Watchdog: never let a stuck modal loop hang the harness.
        if std::time::Instant::now() > self.deadline {
            eprintln!("  watchdog fired -- cancelling drag");
            return windows::Win32::Foundation::DRAGDROP_S_CANCEL;
        }
        // Button released -> commit the drop. This is the standard contract.
        if (keys.0 & MK_LBUTTON.0) == 0 {
            self.released.store(true, Ordering::SeqCst);
            return windows::Win32::Foundation::DRAGDROP_S_DROP;
        }
        S_OK
    }

    fn GiveFeedback(&self, _e: DROPEFFECT) -> HRESULT {
        windows::Win32::Foundation::DRAGDROP_S_USEDEFAULTCURSORS
    }
}

// ------------------------------------------------------------ input inject

fn mouse_to(x: i32, y: i32) {
    unsafe {
        let cx = GetSystemMetrics(SM_CXSCREEN);
        let cy = GetSystemMetrics(SM_CYSCREEN);
        // SendInput absolute coordinates are normalised to 0..65535.
        let nx = (x as i64 * 65535 / (cx as i64 - 1)) as i32;
        let ny = (y as i64 * 65535 / (cy as i64 - 1)) as i32;
        let input = INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx: nx,
                    dy: ny,
                    mouseData: 0,
                    dwFlags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        SendInput(&[input], std::mem::size_of::<INPUT>() as i32);
    }
}

fn mouse_button(down: bool) {
    unsafe {
        let input = INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx: 0,
                    dy: 0,
                    mouseData: 0,
                    dwFlags: if down {
                        MOUSEEVENTF_LEFTDOWN
                    } else {
                        MOUSEEVENTF_LEFTUP
                    },
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        SendInput(&[input], std::mem::size_of::<INPUT>() as i32);
    }
}

// ------------------------------------------------------------ main

fn parse_pt(s: &str) -> Option<(i32, i32)> {
    let (a, b) = s.split_once(',')?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

// A real drag needs a real source window. DoDragDrop only works once the
// calling thread actually owns the mouse input -- which in practice means a
// foreground window that has received a genuine WM_LBUTTONDOWN. Without one,
// injected input is routed to whatever app is in the foreground and
// DoDragDrop blocks forever in its message loop without ever calling
// QueryContinueDrag. (Confirmed empirically: qcd_calls stayed at 0.)
//
// So the simulator opens a small visible window, brings it to the foreground,
// and starts the drag from a mouse-down inside it -- structurally identical to
// grabbing a file icon in Explorer.

struct DragParams {
    to: (i32, i32),
    from: (i32, i32),
    steps: i32,
    delay: u64,
    timeout_ms: u64,
    file: String,
}

static PARAMS: std::sync::OnceLock<DragParams> = std::sync::OnceLock::new();
static RESULT: std::sync::OnceLock<(String, u32, bool, u64)> = std::sync::OnceLock::new();

fn run_drag() {
    let p = PARAMS.get().unwrap();
    let released = Arc::new(AtomicBool::new(false));
    let data: IDataObject = FileDataObject {
        paths: vec![p.file.clone()],
    }
    .into();
    let qcd_calls = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let src: IDropSource = SimDropSource {
        released: released.clone(),
        calls: qcd_calls.clone(),
        deadline: std::time::Instant::now() + std::time::Duration::from_millis(p.timeout_ms),
    }
    .into();

    let (from, to, steps, delay) = (p.from, p.to, p.steps, p.delay);
    // Injected motion runs on another thread: DoDragDrop blocks this one.
    let mover = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(60));
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            let x = from.0 as f32 + (to.0 - from.0) as f32 * t;
            let y = from.1 as f32 + (to.1 - from.1) as f32 * t;
            mouse_to(x as i32, y as i32);
            std::thread::sleep(std::time::Duration::from_millis(delay));
        }
        mouse_to(to.0, to.1);
        std::thread::sleep(std::time::Duration::from_millis(delay.max(8)));
        mouse_button(false);
    });

    let mut effect = DROPEFFECT_NONE;
    let hr = unsafe { DoDragDrop(&data, &src, DROPEFFECT_COPY, &mut effect) };
    let _ = mover.join();

    let outcome = if hr == windows::Win32::Foundation::DRAGDROP_S_DROP {
        "DROP"
    } else if hr == windows::Win32::Foundation::DRAGDROP_S_CANCEL {
        "CANCEL"
    } else {
        "OTHER"
    };
    // effect==COPY means some target accepted it. effect==NONE means the drag
    // ended with nobody taking it -- the failure this harness hunts for.
    let accepted = effect == DROPEFFECT_COPY;
    let _ = RESULT.set((
        outcome.to_string(),
        effect.0,
        accepted,
        qcd_calls.load(Ordering::Relaxed),
    ));
}

unsafe extern "system" fn src_wndproc(
    hwnd: HWND,
    msg: u32,
    wp: windows::Win32::Foundation::WPARAM,
    lp: windows::Win32::Foundation::LPARAM,
) -> windows::Win32::Foundation::LRESULT {
    match msg {
        WM_LBUTTONDOWN => {
            run_drag();
            PostQuitMessage(0);
            windows::Win32::Foundation::LRESULT(0)
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            windows::Win32::Foundation::LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

fn main() -> Result<()> {
    // MUST match the probe's DPI awareness. A DPI-unaware harness is given
    // virtualised coordinates (1536x864 instead of the real 1920x1080), so
    // every screen point it computes lands somewhere else -- WindowFromPoint
    // returns NULL and injected cursor moves miss the target entirely.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| -> Option<String> {
        args.iter()
            .find_map(|a| a.strip_prefix(k).map(|s| s.to_string()))
    };

    let to = get("--to=")
        .and_then(|s| parse_pt(&s))
        .expect("--to=X,Y required");
    // Default start: well above the dragon, in clear space.
    let from = get("--from=")
        .and_then(|s| parse_pt(&s))
        .unwrap_or((to.0, to.1 - 400));
    let steps: i32 = get("--steps=").and_then(|s| s.parse().ok()).unwrap_or(24);
    let delay: u64 = get("--delay=").and_then(|s| s.parse().ok()).unwrap_or(12);
    let timeout_ms: u64 = get("--timeout=").and_then(|s| s.parse().ok()).unwrap_or(8000);

    let file = get("--file=").unwrap_or_else(|| {
        let p = std::env::temp_dir().join("digipet-dragsim-sample.txt");
        let _ = std::fs::write(&p, b"drag-sim payload\n");
        p.to_string_lossy().to_string()
    });

    let _ = PARAMS.set(DragParams {
        to,
        from,
        steps,
        delay,
        timeout_ms,
        file: file.clone(),
    });

    unsafe {
        OleInitialize(None)?;

        let hinst = windows::Win32::System::LibraryLoader::GetModuleHandleW(None)?;
        let cls = windows::core::w!("DragSimSource");
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(src_wndproc),
            hInstance: hinst.into(),
            lpszClassName: cls,
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            hbrBackground: windows::Win32::Graphics::Gdi::HBRUSH(
                (windows::Win32::Graphics::Gdi::COLOR_WINDOW.0 + 1) as isize as *mut _,
            ),
            ..Default::default()
        };
        RegisterClassExW(&wc);

        // Source window centred on the start point.
        let (sw, sh) = (220, 120);
        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST,
            cls,
            windows::core::w!("drag source"),
            WS_POPUP | WS_BORDER,
            from.0 - sw / 2,
            from.1 - sh / 2,
            sw,
            sh,
            None,
            None,
            Some(hinst.into()),
            None,
        )?;
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetForegroundWindow(hwnd);
        let _ = BringWindowToTop(hwnd);

        // Give focus a moment to settle, then press inside the source window.
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(350));
            mouse_to(from.0, from.1);
            std::thread::sleep(std::time::Duration::from_millis(80));
            mouse_button(true);
        });

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        let _ = DestroyWindow(hwnd);
    }

    let (outcome, effect, accepted, qcd) = RESULT
        .get()
        .cloned()
        .unwrap_or_else(|| ("NO_DRAG".into(), 0, false, 0));
    println!(
        "result: hr={outcome} effect={effect:#x} accepted={accepted} qcd_calls={qcd} \
         steps={steps} delay={delay}ms file={file}"
    );
    std::process::exit(if accepted { 0 } else { 1 });
}

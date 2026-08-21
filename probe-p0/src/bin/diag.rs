//! Window-state diagnostic. Answers: is the overlay actually on screen, what
//! extended styles does it really have, and what does WindowFromPoint say?

use windows::core::w;
use windows::Win32::Foundation::{HWND, POINT};
use windows::Win32::Graphics::Gdi::{GetDC, GetPixel, ReleaseDC};
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::WindowsAndMessaging::*;

fn describe_ex(ex: u32) -> String {
    let flags: [(u32, &str); 8] = [
        (WS_EX_LAYERED.0, "LAYERED"),
        (WS_EX_TRANSPARENT.0, "TRANSPARENT"),
        (WS_EX_TOPMOST.0, "TOPMOST"),
        (WS_EX_NOACTIVATE.0, "NOACTIVATE"),
        (WS_EX_TOOLWINDOW.0, "TOOLWINDOW"),
        (WS_EX_COMPOSITED.0, "COMPOSITED"),
        (WS_EX_NOREDIRECTIONBITMAP.0, "NOREDIRECTIONBITMAP"),
        (WS_EX_APPWINDOW.0, "APPWINDOW"),
    ];
    let mut out = Vec::new();
    for (bit, name) in flags {
        if ex & bit != 0 {
            out.push(name);
        }
    }
    format!("{:#010x} [{}]", ex, out.join(" | "))
}

fn main() {
    // MUST match the probe's DPI awareness. A DPI-unaware harness is given
    // virtualised coordinates (1536x864 instead of the real 1920x1080), so
    // every screen point it computes lands somewhere else -- WindowFromPoint
    // returns NULL and injected cursor moves miss the target entirely.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let pos = std::fs::read_to_string("p0-pos.txt").unwrap_or_default();
    let nums: Vec<i32> = pos.split_whitespace().filter_map(|s| s.parse().ok()).collect();
    let (sx, sy, sw, sh) = if nums.len() == 4 {
        (nums[0], nums[1], nums[2], nums[3])
    } else {
        (0, 0, 0, 0)
    };
    println!("sprite rect from p0-pos.txt: {sx},{sy} {sw}x{sh}");

    unsafe {
        for (label, cls) in [
            ("visual", w!("DigipetP0Visual")),
            ("hit", w!("DigipetP0Hit")),
        ] {
            let h = FindWindowW(cls, None).unwrap_or_default();
            if h.0.is_null() {
                println!("\n[{label}] not found");
                continue;
            }
            let mut r = windows::Win32::Foundation::RECT::default();
            let _ = GetWindowRect(h, &mut r);
            let ex = GetWindowLongPtrW(h, GWL_EXSTYLE) as u32;
            let st = GetWindowLongPtrW(h, GWL_STYLE) as u32;
            println!("\n[{label}] hwnd={:?}", h.0);
            println!("  rect     : {},{} -> {},{}", r.left, r.top, r.right, r.bottom);
            println!("  visible  : {}", IsWindowVisible(h).as_bool());
            println!("  exstyle  : {}", describe_ex(ex));
            println!("  style    : {st:#010x} (WS_VISIBLE={})", st & 0x1000_0000 != 0);

            // Is there a layered attribute set via SetLayeredWindowAttributes?
            // If GetLayeredWindowAttributes succeeds, the window is in
            // colour-key/constant-alpha mode rather than per-pixel mode.
            let mut key = windows::Win32::Foundation::COLORREF(0);
            let mut alpha = 0u8;
            let mut flags = LAYERED_WINDOW_ATTRIBUTES_FLAGS(0);
            let lwa = GetLayeredWindowAttributes(h, Some(&mut key), Some(&mut alpha), Some(&mut flags));
            match lwa {
                Ok(()) => println!(
                    "  layered  : SetLayeredWindowAttributes mode (key={:#08x} alpha={alpha} flags={:#x})",
                    key.0, flags.0
                ),
                Err(_) => println!("  layered  : per-pixel (UpdateLayeredWindow) mode"),
            }
        }

        if sw > 0 {
            let screen = GetDC(None);
            println!("\n--- screen pixels & WindowFromPoint ---");
            let samples: [(&str, i32, i32); 5] = [
                ("body centre", sx + 88, sy + 88),
                ("head", sx + 143, sy + 40),
                ("front leg", sx + 108, sy + 116),
                ("gap between legs", sx + 87, sy + 128),
                ("far off-sprite", sx - 300, sy + 20),
            ];
            for (name, px, py) in samples {
                let c = GetPixel(screen, px, py);
                let (r, g, b) = (c.0 & 0xff, (c.0 >> 8) & 0xff, (c.0 >> 16) & 0xff);
                let h = WindowFromPoint(POINT { x: px, y: py });
                let mut cls = [0u16; 128];
                let n = GetClassNameW(h, &mut cls);
                let cname = String::from_utf16_lossy(&cls[..n as usize]);
                println!(
                    "  {name:18} ({px},{py}) screen_rgb=({r},{g},{b})  WindowFromPoint={:?} class={cname}",
                    h.0
                );
            }
            ReleaseDC(None, screen);
        }
    }
}

//! Automated verification of item 2: is the click-through boundary actually
//! the sprite's alpha silhouette, or is it a bounding box?
//!
//! Method: for each sampled screen point, move the real cursor there, let the
//! probe's poll loop settle, then ask WindowFromPoint what window owns that
//! point. WindowFromPoint is the right oracle because it is the same call the
//! OLE drag loop uses to resolve a drop target -- so this test measures
//! click-through and drop-targetability at once.
//!
//! Expected  = sprite alpha >= 128 at that point
//! Actual    = WindowFromPoint returns one of the probe's windows
//!
//! Two failure classes are reported separately because they mean very
//! different things:
//!   MISS  expected solid, but the point is click-through  -> dragon is dead
//!   LEAK  expected transparent, but we own the point      -> we are eating
//!                                                            the user's clicks
//!
//! Usage: hittest-check <step_px> [--settle=MS]

#[path = "../sprite.rs"]
mod sprite;

use windows::core::w;
use windows::Win32::Foundation::{HWND, POINT};
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::WindowsAndMessaging::{
    FindWindowW, GetCursorPos, SetCursorPos, WindowFromPoint,
};

use sprite::Sprite;

fn main() {
    // MUST match the probe's DPI awareness. A DPI-unaware harness is given
    // virtualised coordinates (1536x864 instead of the real 1920x1080), so
    // every screen point it computes lands somewhere else -- WindowFromPoint
    // returns NULL and injected cursor moves miss the target entirely.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let step: i32 = args
        .first()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let settle: u64 = args
        .iter()
        .find_map(|a| a.strip_prefix("--settle="))
        .and_then(|v| v.parse().ok())
        .unwrap_or(35);

    // Which contract are we holding the window to?
    //   any  (default) alpha > 0   -- what Windows enforces for a raw
    //                                 per-pixel-alpha layered window
    //   hard           alpha >= 128 -- what a deliberately thresholded hit
    //                                 mask (variant r3) enforces
    let hard_rule = args.iter().any(|a| a == "--rule=hard");
    let pos = std::fs::read_to_string("p0-pos.txt").expect("p0-pos.txt not found -- is the probe running?");
    let nums: Vec<i32> = pos
        .split_whitespace()
        .filter_map(|s| s.parse().ok())
        .collect();
    let (sx, sy, sw, sh) = (nums[0], nums[1], nums[2], nums[3]);
    println!(
        "sprite rect: {sx},{sy} {sw}x{sh}  step={step}px settle={settle}ms rule={}",
        if hard_rule { "alpha>=128 (hard mask)" } else { "alpha>0 (windows default)" }
    );

    let sp = Sprite::build(false);

    let (visual, hit) = unsafe {
        (
            FindWindowW(w!("DigipetP0Visual"), None).unwrap_or_default(),
            FindWindowW(w!("DigipetP0Hit"), None).unwrap_or_default(),
        )
    };
    println!("probe windows: visual={:?} hit={:?}", visual.0, hit.0);
    if visual.0.is_null() && hit.0.is_null() {
        eprintln!("no probe windows found -- aborting");
        std::process::exit(1);
    }

    let ours = |h: HWND| {
        (!visual.0.is_null() && h.0 == visual.0) || (!hit.0.is_null() && h.0 == hit.0)
    };

    // Remember where the cursor was so we can put it back.
    let mut saved = POINT::default();
    unsafe {
        let _ = GetCursorPos(&mut saved);
    }

    let mut tested = 0usize;
    let mut miss = 0usize;
    let mut leak = 0usize;
    let mut solid_expected = 0usize;
    let mut edge_disagreements = 0usize;
    let mut miss_examples: Vec<(i32, i32)> = Vec::new();
    let mut leak_examples: Vec<(i32, i32)> = Vec::new();

    // Sample the sprite bounding box plus a 40px margin, so we also catch a
    // window that is grabbing more than its silhouette.
    let margin = 40;
    let mut y = -margin;
    while y < sh + margin {
        let mut x = -margin;
        while x < sw + margin {
            let (px, py) = (sx + x, sy + y);
            // Two candidate rules. Windows' documented behaviour for a
            // per-pixel-alpha layered window is that ANY non-zero alpha is
            // solid -- there is no threshold to tune. hit_local's >=128 is our
            // own convention, kept here only to show the divergence on the
            // anti-aliased edge.
            let expected = if hard_rule { sp.hit_local(x, y) } else { sp.alpha_at(x, y) > 0 };
            let expected_hard = sp.hit_local(x, y);
            if expected_hard != expected {
                edge_disagreements += 1;
            }
            if expected {
                solid_expected += 1;
            }

            unsafe {
                let _ = SetCursorPos(px, py);
            }
            std::thread::sleep(std::time::Duration::from_millis(settle));
            let actual = unsafe { ours(WindowFromPoint(POINT { x: px, y: py })) };

            tested += 1;
            if expected && !actual {
                miss += 1;
                if miss_examples.len() < 8 {
                    miss_examples.push((x, y));
                }
            } else if !expected && actual {
                leak += 1;
                if leak_examples.len() < 8 {
                    leak_examples.push((x, y));
                }
            }
            x += step;
        }
        y += step;
    }

    unsafe {
        let _ = SetCursorPos(saved.x, saved.y);
    }

    println!("\n--- hit-test verification ---");
    println!("points tested        : {tested}");
    println!("expected solid       : {solid_expected}");
    println!("MISS (dead dragon)   : {miss}");
    println!("LEAK (stolen clicks) : {leak}");
    println!("edge pixels where >0 and >=128 disagree: {edge_disagreements}");
    if !miss_examples.is_empty() {
        println!("  miss examples (sprite-local): {miss_examples:?}");
    }
    if !leak_examples.is_empty() {
        println!("  leak examples (sprite-local): {leak_examples:?}");
    }

    // The bounding-box discriminator. These points are inside the sprite's
    // bounding box but outside its silhouette; a naive rect hit test passes
    // them, a real alpha test rejects them. If these read as ours, the
    // "alpha hit testing" claim is false.
    println!("\n--- bounding-box discriminator ---");
    let probes: [(&str, i32, i32); 5] = [
        ("gap between the legs", 87, 128),
        ("notch behind the wing", 150, 120),
        ("under the neck", 118, 108),
        ("above the tail", 30, 60),
        ("top-left corner of bbox", 4, 4),
    ];
    let mut discriminator_ok = true;
    for (name, lx, ly) in probes {
        let expected = if hard_rule { sp.hit_local(lx, ly) } else { sp.alpha_at(lx, ly) > 0 };
        unsafe {
            let _ = SetCursorPos(sx + lx, sy + ly);
        }
        std::thread::sleep(std::time::Duration::from_millis(settle * 3));
        let actual = unsafe { ours(WindowFromPoint(POINT { x: sx + lx, y: sy + ly })) };
        let verdict = if expected == actual { "ok" } else { "MISMATCH" };
        if expected != actual {
            discriminator_ok = false;
        }
        println!("  {name:26} local({lx},{ly}) expected={expected:5} actual={actual:5} {verdict}");
    }

    unsafe {
        let _ = SetCursorPos(saved.x, saved.y);
    }

    let pass = miss == 0 && leak == 0 && discriminator_ok;
    println!(
        "\nVERDICT: {}",
        if pass { "PASS" } else { "FAIL" }
    );
    std::process::exit(if pass { 0 } else { 1 });
}

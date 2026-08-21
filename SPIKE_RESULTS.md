# Digipet overlay spike — results

**All five items addressed. Four proven, one proven-with-a-serious-caveat.**

Two codebases:

- `probe-p0/` — a standalone Win32 probe with no Tauri and no WebView2, built
  first to answer item 3 before committing to a stack. Includes three reusable
  harnesses (`drag-sim`, `hittest-check`, `diag`).
- `digipet-app/` — the Tauri 2 spike proper, built on the architecture P0
  selected.

Test machine: Windows 11 26200, i5-1235U (12 logical cores), single 1920×1080
display at **125% scaling**, WebView2 runtime 151.0.4129.86.

---

## Verdicts

| # | Item | Verdict |
|---|------|---------|
| 1 | Transparent always-on-top overlay | **Proven** |
| 2 | Click-through with alpha hit-testing | **Proven** — the brief's suggested mechanism is the worst of four |
| 3 | File drop onto the dragon | **Proven** — synthetic *and* real Explorer drags |
| 4 | Move to Recycle Bin | **Proven** — 7/7 validation tests |
| 5 | Packaged build behaviour | **Proven with caveats** — works, but idle CPU is ~67× over budget |

**The one number that should change a decision: the packaged app idles at
66.9% of one core.** The click-through architecture is not responsible — it
costs ~0.2%. The cost is WebView2 rendering a full-screen transparent overlay,
and it is only partly fixable. Details under item 5.

---

## The headline architectural result

The premise of item 3 — "a `WS_EX_TRANSPARENT` window is invisible to OLE
drag-and-drop" — is **correct**, and the mitigation the brief proposed (detect
drag state, temporarily disable click-through) **does not work**. It fails in a
way hand-testing would likely have missed and shipped.

The problem dissolves under a different mechanism. **Windows already performs
per-pixel alpha hit-testing, for free.** On a layered window presented via
`UpdateLayeredWindow`, pixels with alpha 0 are click-through automatically —
no polling, no hooks, no style toggling. `WindowFromPoint` honours it, and
since that is the call OLE's drag loop uses to resolve a drop target,
drag-and-drop works through the same mechanism with no special handling.

The catch that forces the whole architecture: **this is a property of
`UpdateLayeredWindow` surfaces only.** A WebView2 transparent window is
DirectComposition-composited and hit-tests over its entire rect regardless of
canvas alpha. The webview can never be the hit surface.

### Recommended architecture (built and verified)

- **Visual window** — the Tauri/WebView2 window. Full work area, transparent,
  always-on-top, permanently `WS_EX_TRANSPARENT`. Never hit-tests, never
  clipped. Renders the pet *and* effects with unlimited bleed.
- **Hit surface** — a bare Win32 layered window on its own STA thread, sized to
  the sprite, presented with a hard-thresholded alpha mask at alpha 1
  (imperceptible, but non-zero and therefore solid to the mouse). Owns
  hit-testing, dragging, and the `IDropTarget`.

---

## Measured comparison of all four approaches (P0)

20 deliberately fast synthetic drops each (3 mouse-move steps, 1 ms apart —
far faster than a human), plus a 598-point cursor/`WindowFromPoint` grid.

| Variant | Mechanism | Fast drops | Hit grid | Idle CPU¹ | Effects outside silhouette |
|---|---|---|---|---|---|
| `t` | `WS_EX_TRANSPARENT` + 60 Hz poll | **14/20** ❌ | pass | 0.83% | ✅ |
| `t` +halo | inflated region during drag | **15/20** ❌ | pass | 0.83% | ✅ |
| `r` | `SetWindowRgn` to silhouette | 20/20 ✅ | pass | ~0.2% | ❌ **clipped** |
| `a` | per-pixel alpha, single window | 20/20 ✅ | pass | 0.21% | ✅ |
| `r3` | **split (recommended)** | 20/20 ✅ | pass | ~0.2% | ✅ |

¹ Percent of **one** core with animation frozen, isolating hit-testing from
rendering. Divide by 12 for percent of total CPU.

---

## Item 1 — Transparent always-on-top overlay

**Proven**, in both the probe and the packaged Tauri build.

Borderless, layered, topmost, sized to the work area in physical pixels, pet
walks left/right along the bottom and bounces at both edges.

`WS_EX_NOACTIVATE` and `WS_EX_TOOLWINDOW` are load-bearing: without the first
the overlay steals focus from whatever the user is working in; without the
second it appears in Alt+Tab, which is wrong for a companion.

Verified on the packaged build (`verify-overlay.ps1`): `Tauri Window` carries
`ex=0x080c01b8`, which includes `WS_EX_TRANSPARENT`, and the hit surface
carries `0x08080088` (LAYERED | TOPMOST | NOACTIVATE | TOOLWINDOW).

## Item 2 — Click-through with alpha hit-testing

**Proven.** 598 sampled points, **0 misses, 0 leaks**, against the correct
contract for each variant. Re-verified end-to-end on the packaged Tauri build:
6/6 probes correct.

Hit-testing is genuinely per-pixel, not a bounding box. The placeholder sprite
was built with deliberate concavities to make that falsifiable:

| Probe point | Inside bbox? | Expected | Actual (packaged build) |
|---|---|---|---|
| body centre | yes | solid | `DigipetHitSurface` ✅ |
| head | yes | solid | `DigipetHitSurface` ✅ |
| front leg | yes | solid | `DigipetHitSurface` ✅ |
| gap between the legs | yes | click-through | `Chrome_RenderWidgetHostHWND` ✅ |
| bbox top-left corner | yes | click-through | `Chrome_RenderWidgetHostHWND` ✅ |
| off-sprite | no | click-through | `Chrome_RenderWidgetHostHWND` ✅ |

The gap between the legs resolving to the window *behind* the overlay is direct
evidence that clicks fall through.

### CPU cost of hit-testing

Polling was never the problem. At 60 Hz, `GetCursorPos` plus an array lookup
costs **0.83% of one core**; at 120 Hz it measured 0.60%, which is
indistinguishable within noise — do not read that as 120 Hz being cheaper. The
alpha and split variants poll nothing and sit at ~0.2%, which is message-loop
overhead alone.

Polling was rejected for **correctness** (item 3), not cost.

### Finding: you cannot choose the alpha threshold

Windows treats **any non-zero alpha as solid**. Four grid points disagreed with
our `>= 128` convention; all four had alpha 63 or 127 — anti-aliased silhouette
edge pixels.

The clickable and droppable region is *exactly* the alpha > 0 region. A sprite
with a soft edge is clickable to its faintest pixel; a sprite with a baked-in
glow is clickable across the whole glow.

**Quantified on real artwork.** Given a supplied dragon reference sheet and
keying its background to synthesise alpha:

```
alpha > 0    : 608,432 px   <- what Windows would make clickable
alpha >= 128 : 506,402 px   <- thresholded hit mask
inflation    : 1.20x        halo = 102,030 px
```

102,000 pixels of low-alpha halo — drop shadow and antialiasing. Without
thresholding, the dragon's *shadow* would be clickable and droppable.

**Mitigation, and a second argument for the split:** author the hit mask
separately from the visual sprite's alpha, hard-thresholded. Variant `r3` does
this and verifies clean (0 miss, 0 leak) against `>= 128`; variant `a` is stuck
with whatever the artwork's alpha happens to be. `HitMask::from_rgba` is where
this happens in the app.

## Item 3 — File drop onto the dragon

**Proven.** 20/20 fast synthetic drops on variants `a`, `r`, `r3`; paths
captured; pet flashes. Nothing is deleted at this stage.

**Confirmed with real Windows Explorer drags** — two files dragged by hand onto
the *walking* pet, both accepted with correct paths:

```
DROP at (1131, 701)  over_sprite=true  ->  C:\dev\digipet\droptest\DRAG-ME.txt
DROP at (1491, 694)  over_sprite=true  ->  C:\dev\digipet\droptest\DRAG-ME-2.txt
```

Explorer supplies drag images via `IDragSourceHelper` and implements
`IDropSourceNotify`; the synthetic harness does neither. It made no difference —
target resolution behaves identically, and a moving target is not a problem.

### Why the brief's proposed mitigation fails

Variant `t` loses **6 of 20** fast drops. The logs show why:

- Variant `a` logs `DragEnter` at y=967 — first contact with the sprite.
- Variant `t` logs `DragEnter` at y=1010 — *the drop point itself*.

OLE only re-resolves the drop target on a mouse move. When the window becomes
solid at the moment the cursor touches a pixel, a drop released in the same
motion arrives before OLE has noticed the window exists. At human speed it
usually works, which is exactly what makes it dangerous.

### The halo mitigation does not rescue it — 15/20

Inflating the hit region during a drag has a circular dependency: you only
learn a drag is in progress from `IDropTarget::DragEnter`, which is the
callback that is not firing. The halo activates after the event it was meant to
catch. 15/20 vs 14/20 is noise.

The only way to break the circle would be a global `WH_MOUSE_LL` hook inferring
drag state from button-down plus movement, which cannot distinguish a file drag
from a rubber-band selection and is a known antivirus heuristic trigger.
**Abandoned.**

### Remaining caveats

1. **Pass-through drops verified by inference, not by dropping.**
   `WindowFromPoint` at off-sprite points returns the window behind, and that is
   the same call OLE uses — but no actual drops were performed onto the desktop
   or other apps, because that would have copied files around as a side effect.
2. **UIPI untested.** If the app is ever elevated and Explorer is not, drops are
   silently discarded with no error. Everything here ran unelevated.
3. `dragDropEnabled: false` is set on the Tauri window deliberately. Leaving
   wry's own drop handler registered would put a second `IDropTarget` over the
   same screen area, and which one wins would depend on z-order.

## Item 4 — Move to Recycle Bin

**Proven.** `IFileOperation` with `FOFX_RECYCLEONDELETE | FOFX_EARLYFAILURE`.

**Deliberately not `SHFileOperation` with `FOF_ALLOWUNDO`**, which is the
obvious approach and is wrong here: it silently falls back to a *permanent
delete* when an item cannot be recycled (too large for the bin, a network path,
a volume with no bin). When the requirement is "never permanently delete",
failing loudly is the correct behaviour.

Validation (`safepath.rs`) runs in a specific order, and the order is the point:

1. reject traversal syntax up front (cheap, clear error)
2. `canonicalize` — resolves symlinks, junctions, `..`, and 8.3 short names
3. re-validate the **resolved** target against the allowlist

Validating before resolving is the classic mistake: a symlink at an allowed path
can point anywhere, so a check on the link path tells you nothing about what
gets deleted.

**7/7 unit tests pass**, including that `C:\Data` is not treated as the parent
of `C:\DataBackup` (component-wise comparison, not string prefix).

Wired to the drop from item 3 behind a confirmation dialog. Paths are validated
*before* the prompt — prompting about something we would refuse anyway is worse
than saying nothing.

### The dialog cannot be HTML

The overlay is click-through by construction, so nothing rendered in it can ever
be clicked. The confirmation is a native `MessageBoxW` on a worker thread.

**This generalises: every interactive UI in this app — settings, menus, dialogs
— must be a separate real window.** Worth knowing before anyone designs a panel
that renders into the overlay.

## Item 5 — Packaged build behaviour

**Proven with caveats.** Everything works in the packaged release build. Idle
CPU does not meet the budget.

### Idle CPU and RAM, 10 minutes, packaged build

Measured across the **whole process tree** — a Tauri app is 7 processes, and
reading only `digipet-app.exe` would have reported ~39 MB instead of ~400 MB.

```
avg CPU      : 66.912% of 1 core   5.576% of 12 cores
working set  : 438.1 MB -> 347.4 MB  (delta -90.7 MB)
private      : 216.0 MB -> 215.9 MB  (delta  0.0 MB)
processes    : 7
```

**No memory leak** — private bytes flat over 10.8 minutes, working set actually
fell 91 MB as WebView2 trimmed. CPU was stable throughout (64.6–68.9%), no
drift.

But 66.9% of a core against a ~1% budget is a failure, so it was decomposed
(45 s samples, packaged build, runtime-switchable knobs):

| effects | clear | emit | CPU (1 core) |
|---|---|---|---|
| on | full | 60 Hz | 72.4% |
| off | full | 60 Hz | 70.4% |
| on | dirty | 60 Hz | 72.4% |
| **off** | **dirty** | **60 Hz** | **37.4%** |
| on | dirty | 2 Hz | 55.4% |
| **off** | **dirty** | **2 Hz** | **21.3%** |

Three roughly independent costs, plus a floor:

| Cost | Approx. |
|---|---|
| Glow + sparks (radial gradient per frame) | ~34% of a core |
| Full-canvas clear at 1920×1080 | ~33% of a core |
| 60 Hz position events over Tauri IPC | ~16% of a core |
| **Floor: WebView2 compositing a full-screen transparent surface** | **~21% of a core** |

Two things follow, and the second is the important one.

**The click-through architecture is not the problem.** Hit-testing is ~0.2% and
needs no polling. Every number above is rendering and IPC.

**There is a hard floor of ~21% of a core** for a full-screen transparent
WebView2 running a `requestAnimationFrame` loop with almost nothing in it. That
is 1.8% of total CPU, still above budget, before drawing anything real. For an
app whose entire premise is sitting on the desktop all day, this is the finding
most likely to matter.

Untested and recommended next: **shrink the visual window** from the full work
area to a small window that moves with the pet. P0 showed the same shape — a
full-work-area layered window cost 44% of a core while its hit-testing cost
0.2% — which suggests the surface area being composited, not the drawing, is
what dominates. If that does not bring it down, the visual layer may need to be
a native layered window rather than WebView2, which would cost the ability to
author effects in HTML/canvas.

### Fullscreen apps

**Detected and handled**, after fixing a bug that made it useless.

Naive geometry does not work: **a maximised window is indistinguishable from a
fullscreen one by rect comparison**, because Windows gives maximised windows an
invisible resize border, so the window rect *overhangs* the monitor. Measured on
a normal maximised Chrome:

```
foreground rect : -9,-9 -> 1929,1089
monitor rect    :  0,0  -> 1920,1080
would report FULLSCREEN : True     <- wrong
```

The overlay was hiding itself whenever a maximised browser was focused. Now:
`SHQueryUserNotificationState` as the primary signal (the documented way to ask
"is the user in something that should not be interrupted"), `IsZoomed` excluded
explicitly, and an *exact* rect match as a fallback for borderless-fullscreen
windows that set neither. When fullscreen is detected both layers hide.

### Display scaling

**125% verified** — it is this machine's setting, so every measurement in this
document was taken under it. The app declares `PER_MONITOR_AWARE_V2` and works
entirely in physical pixels: it correctly sees 1920×1080 where the shell reports
1536×864.

**150% untested.** Changing display scaling requires a system settings change
that was not made unattended. To cover it: set 150% manually and re-run
`verify-overlay.ps1`.

### SmartScreen and Defender

| Artifact | Size | Signature |
|---|---|---|
| `digipet-app.exe` | 8.76 MB | **NotSigned** |
| `digipet_0.1.0_x64_en-US.msi` | 2.95 MB | **NotSigned** |
| `digipet_0.1.0_x64-setup.exe` | 1.86 MB | **NotSigned** |

**Defender: clean.** Real-time protection on, engine 1.1.26070.7, explicit
custom scan of all three artifacts, 0 threat detections, nothing quarantined.

**SmartScreen: conditions met, dialog not observed.** The two mechanisms are
routinely conflated and are not the same thing. Defender scans on-disk content
regardless of origin. SmartScreen App Reputation only engages for files carrying
a **Mark of the Web** — an alternate data stream written by browsers and mail
clients. A locally compiled binary has none, so testing the fresh build would
give a *falsely clean* result.

Tagged a copy of the installer with `ZoneId=3` to simulate a download; it now
has exactly the trigger conditions (unsigned + MOTW + no reputation). Actually
observing the "Windows protected your PC" dialog requires double-clicking an
installer, which was not done unattended. Expect the prompt, and expect it to
persist until the binary accumulates reputation or is signed with an EV
certificate.

---

## Things tried and abandoned

| Approach | Why abandoned |
|---|---|
| `WS_EX_TRANSPARENT` toggling (variant `t`) | 14/20 fast drops. Correctness, not cost. |
| Drag-halo mitigation | 15/20. Circular — needs the `DragEnter` it is meant to enable. |
| `WH_MOUSE_LL` hook for drag detection | Cannot distinguish a file drag from a rubber-band selection; AV heuristic risk. Not implemented. |
| `SetWindowRgn` (variant `r`) | Correct (20/20) but one region serves both hit-testing and clipping, so nothing renders outside the silhouette — no fire, glow, shadow. Kept as a control. |
| Unioning effect shapes into the region | Would rebuild a many-hundred-rect region per frame, and would silently break item 3 by making empty space inside a flame droppable. |
| `SHFileOperation` + `FOF_ALLOWUNDO` | Silently permanently deletes when it cannot recycle. |
| Drag source without a window | `DoDragDrop` blocks forever without ever calling `QueryContinueDrag`. Fixed by giving the simulator a real foreground source window. |
| Canvas dirty-rect alone, effects alone | Individually near-useless at 60 Hz emit (72.4% → 72.4%). Only the combination helps. |

---

## Traps worth recording

Each of these produced a **silently wrong result rather than an error**, which
is what made them expensive.

**DPI awareness must match across processes.** A DPI-unaware tool exchanging
screen coordinates with a DPI-aware one is handed virtualised values (1536×864
instead of 1920×1080). `WindowFromPoint` returned NULL for every point and the
drag simulator aimed at the wrong place — a result that looked exactly like "the
overlay is broken". The tell was `diag` reporting the window rect as 1536×864
when it had been created at 1920×1080.

**`WS_EX_LAYERED` on a WebView2 window renders nothing.** Added alongside
`WS_EX_TRANSPARENT` on the visual layer, it puts a DirectComposition window into
a presentation mode where content must arrive via `UpdateLayeredWindow` — which
nothing calls. The window reported correct styles, correct rect, `visible=true`,
and correct hit-testing, and drew absolutely nothing. `LAYERED` belongs on the
hit surface and nowhere else.

**`cargo build --release` does not produce a shippable binary.** It builds the
Rust side but skips the frontend embed, so the release exe loaded
`localhost:1420` and showed `ERR_CONNECTION_REFUSED`. This masqueraded as a
rendering bug for two rounds of debugging. Always go through `tauri build`.

**Maximised is not fullscreen** (see item 5) — maximised window rects overhang
the monitor.

**PowerShell P/Invoke, twice.** `DllImport` defaults to ANSI marshalling, so
`*W` APIs returned class names truncated at the first embedded null
(`"DigipetHitSurface"` → `"D"`). And PowerShell marshals `$null` for a `string`
parameter as `""`, not NULL, so `FindWindowW(class, $null)` searched for a
window with a *blank title* and never matched.

**`PrintWindow` cannot capture a transparent DirectComposition window.** It
returns black whether or not the canvas drew anything, so it cannot be used to
verify rendering. It *can* capture an opaque page — which is how the
`ERR_CONNECTION_REFUSED` error page was found. Rendering was ultimately
confirmed by CPU signature (a running `requestAnimationFrame` loop burns
measurable CPU; a page that threw during boot does not).

---

## Architecture consequences to accept or reject

These are design constraints the spike discovered, not implementation details.

1. **The webview receives no mouse events.** Click detection, dragging, and drop
   handling all live in Rust; the frontend is render-only. Arguably correct for
   this stack, but it is not where a web developer would look for the
   interaction layer.
2. **Any clickable UI must be a separate native window.** Settings, menus,
   dialogs — none can render into the overlay.
3. **The hit mask must be authored separately from the artwork**, hard
   thresholded, or the pet's glow and shadow become clickable.
4. **Idle CPU is the open risk**, not correctness. Everything works; the
   question is whether ~21% of a core (floor) is acceptable for something that
   runs all day, and whether shrinking the visual window fixes it.

---

## Reproducing

```bash
# P0 probe
cd probe-p0 && cargo build --release
./target/release/probe-p0.exe r3 --still     # variants: t | r | a | r3
./target/release/hittest-check.exe 10 --rule=hard
./run-drops.sh "label" 3 1 20

# Tauri app -- must be `tauri build`, not `cargo build`
cd digipet-app && npm install && npm run tauri build
powershell -File ./verify-overlay.ps1
powershell -File ./measure-packaged.ps1 -Minutes 10
powershell -File ./check-trust.ps1

# Perf knobs on the packaged build
DIGIPET_EFFECTS=0 DIGIPET_DIRTY_RECT=1 DIGIPET_EMIT_HZ=2 ./digipet-app.exe
```

**Note:** `hittest-check` and `drag-sim` take control of the mouse pointer.

## Not built, by instruction

AI, voice, file search/indexing, real artwork, settings UI, macOS support. The
platform trait (`src-tauri/src/platform/mod.rs`) is written in terms of what the
overlay needs rather than Win32 primitives, so a macOS backend can be added
without reshaping it — `ignoresMouseEvents` and a shaped child window are the
direct equivalents.

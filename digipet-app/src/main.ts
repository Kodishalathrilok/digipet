// digipet spike -- frontend.
//
// This layer is a RENDERER ONLY. It receives no mouse events, because the
// window is permanently WS_EX_TRANSPARENT: all interaction (clicks, dragging,
// file drops) is handled in Rust by a separate invisible hit-surface window.
//
// The consequence to keep in mind while reading: there are no event handlers
// here, and there cannot be. Anything that needs a click has to be a real
// native window.

import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

type Rect = { x: number; y: number; w: number; h: number };
type SpritePayload = { w: number; h: number; rgba: number[] };
type PosPayload = { x: number; y: number };
type DropPayload = { paths: string[]; x: number; y: number };
type RenderConfig = { effects: boolean; dirty_rect: boolean };

const canvas = document.getElementById("stage") as HTMLCanvasElement;
const ctx = canvas.getContext("2d", { alpha: true })!;
const hud = document.getElementById("hud") as HTMLDivElement;

let work: Rect = { x: 0, y: 0, w: window.innerWidth, h: window.innerHeight };
let sprite: ImageBitmap | null = null;
let spriteW = 0;
let spriteH = 0;

// Position in *screen* coordinates, pushed from Rust, which owns it.
let petX = 0;
let petY = 0;

let cfg: RenderConfig = { effects: true, dirty_rect: false };
// Position is interpolated toward the last value Rust sent, so the event rate
// can drop well below the frame rate without the walk looking stepped.
let targetX = 0;
let targetY = 0;
let prevDrawRect: [number, number, number, number] | null = null;

let flashUntil = 0;
let lastDrop: string[] = [];
let frames = 0;
let fps = 0;
let lastFpsAt = performance.now();

function resize() {
  // The window is sized in physical pixels by Rust. Match the backing store to
  // devicePixelRatio so the sprite is not resampled at 125%/150% scaling.
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(window.innerWidth * dpr);
  canvas.height = Math.round(window.innerHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener("resize", resize);

async function boot() {
  resize();

  work = await invoke<Rect>("get_work_area");
  cfg = await invoke<RenderConfig>("get_render_config");

  const s = await invoke<SpritePayload>("get_sprite");
  spriteW = s.w;
  spriteH = s.h;
  const bytes = new Uint8ClampedArray(s.rgba);
  const img = new ImageData(bytes, s.w, s.h);
  sprite = await createImageBitmap(img);

  await listen<PosPayload>("pet:pos", (e) => {
    targetX = e.payload.x;
    targetY = e.payload.y;
    if (petX === 0 && petY === 0) {
      petX = targetX;
      petY = targetY;
    }
  });

  await listen<DropPayload>("pet:drop", async (e) => {
    flashUntil = performance.now() + 700;
    lastDrop = e.payload.paths;
    // The confirmation lives in Rust because it needs a real, clickable
    // window -- this overlay cannot receive a click by construction.
    const report = await invoke<{ path: string; ok: boolean; detail: string }[]>(
      "confirm_and_recycle",
      { paths: e.payload.paths },
    );
    console.log("recycle result", report);
    lastDrop = report.map((r) => `${r.ok ? "OK " : "NO "} ${r.detail}`);
  });

  requestAnimationFrame(draw);
}

function draw(now: number) {
  frames++;
  if (now - lastFpsAt >= 1000) {
    fps = Math.round((frames * 1000) / (now - lastFpsAt));
    frames = 0;
    lastFpsAt = now;
  }

  // Ease toward the last position Rust reported. At 60Hz events this is a
  // no-op; at lower rates it hides the coarser update interval.
  petX += (targetX - petX) * 0.35;
  petY += (targetY - petY) * 0.35;

  if (cfg.dirty_rect && prevDrawRect) {
    // Clear only what was painted last frame. The pet plus its glow occupies a
    // small fraction of a 1920x1080 work area, so clearing the whole canvas
    // every frame is almost entirely wasted work.
    const [dx, dy, dw, dh] = prevDrawRect;
    ctx.clearRect(dx, dy, dw, dh);
  } else {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  if (sprite) {
    // Screen coords -> window-local coords.
    const x = petX - work.x;
    const y = petY - work.y;
    const flashing = now < flashUntil;

    // --- effects that deliberately bleed OUTSIDE the silhouette -------------
    // This is the whole reason the architecture splits rendering from
    // hit-testing. A region-clipped window could not draw any of this. None
    // of it is clickable, because the hit surface is a separate window with a
    // hard-thresholded mask of the body only.
    const cx = x + spriteW / 2;
    const cy = y + spriteH / 2;
    // Remember the painted area (sprite plus glow radius) for the next clear.
    const pad = cfg.effects ? spriteW * 1.6 : 8;
    prevDrawRect = [cx - pad, cy - pad, pad * 2, pad * 2];
    const pulse = 0.5 + 0.5 * Math.sin(now / 400);
    if (cfg.effects) {
    const glowR = spriteW * (flashing ? 1.5 : 0.95 + 0.1 * pulse);
    const glow = ctx.createRadialGradient(cx, cy, spriteW * 0.2, cx, cy, glowR);
    const tint = flashing ? "255,170,60" : "90,220,160";
    glow.addColorStop(0, `rgba(${tint},${flashing ? 0.5 : 0.22})`);
    glow.addColorStop(1, `rgba(${tint},0)`);
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(cx, cy, glowR, 0, Math.PI * 2);
    ctx.fill();

    // A few sparks trailing well past the body, same point.
    for (let i = 0; i < 7; i++) {
      const t = (now / 900 + i / 7) % 1;
      const a = (1 - t) * (flashing ? 0.9 : 0.35);
      const px = cx - spriteW * 0.55 - t * spriteW * 0.9;
      const py = cy - Math.sin(t * Math.PI * 2 + i) * spriteH * 0.45;
      ctx.fillStyle = `rgba(${tint},${a})`;
      ctx.beginPath();
      ctx.arc(px, py, 3 + 4 * (1 - t), 0, Math.PI * 2);
      ctx.fill();
    }
    }

    // --- the dragon itself --------------------------------------------------
    ctx.drawImage(sprite, x, y);
    if (flashing) {
      // Tint only where the sprite is, using it as its own mask.
      ctx.save();
      ctx.globalCompositeOperation = "source-atop";
      ctx.fillStyle = "rgba(255,180,60,0.75)";
      ctx.fillRect(x, y, spriteW, spriteH);
      ctx.restore();
    }
  }

  if (hud.style.display !== "none") {
    hud.textContent =
      `pos ${petX},${petY}  fps ${fps}  dpr ${window.devicePixelRatio}\n` +
      `win ${window.innerWidth}x${window.innerHeight}  work ${work.w}x${work.h}\n` +
      (lastDrop.length ? lastDrop.join("\n") : "no drops yet");
  }

  requestAnimationFrame(draw);
}

// Debug HUD via ?hud=1, since there is no way to click a toggle.
if (new URLSearchParams(location.search).has("hud")) {
  hud.style.display = "block";
}

boot().catch((e) => console.error("boot failed", e));

"""Turn the supplied walk-cycle sheet into game-ready RGBA frames.

The sheet is RGB on parchment with no alpha channel, so alpha has to be
synthesised. Three things make this harder than a simple colour key:

  * The parchment carries a vignette, so a single background colour leaves
    patches behind at the edges of the sheet. Keying is therefore done by
    FLOOD FILL seeded from each cell's border: only background *connected* to
    the edge is removed, which tolerates the gradient and cannot punch holes
    in the dragon.
  * Each cell has a caption ("1. CONTACT") that is not background-coloured and
    would survive any key, so the caption band is cropped off geometrically.
  * Every frame sits on a soft ground shadow that runs continuously across the
    row, which is why automatic gutter detection fails -- the whole sheet reads
    as one connected blob. Slicing uses a fixed geometric grid instead.

Output frames share ONE canvas and a common baseline. That matters more than it
looks: tight-cropping each frame independently would make the dragon jitter
vertically as the cycle plays, because every pose has a different bounding box.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(r"C:\dev\digipet\digipet-app\assets\frames")
SHEET = Path(r"C:\Users\kodis\Downloads\ChatGPT Image Aug 19, 2026, 04_02_34 PM.png")

COLS, ROWS = 4, 4
TITLE_H = 118      # title + subtitle band above the grid
CAPTION_H = 60     # caption strip at the bottom of each cell
SHADOW_TRIM = 14   # rows of ground shadow to drop
FLOOD_TOL = 42     # how far from the seed colour still counts as background
MIN_BLOB = 40      # discard speckle smaller than this many pixels


def flood_background(rgb: np.ndarray) -> np.ndarray:
    """Alpha mask: 0 where background (connected to the cell border), else 255."""
    h, w, _ = rgb.shape
    im = Image.fromarray(rgb, "RGB")
    SENT = (255, 0, 255)  # cannot occur in this artwork
    seeds = []
    for x in range(0, w, 12):
        seeds += [(x, 0), (x, h - 1)]
    for y in range(0, h, 12):
        seeds += [(0, y), (w - 1, y)]
    for s in seeds:
        try:
            ImageDraw.floodfill(im, s, SENT, thresh=FLOOD_TOL)
        except Exception:
            pass
    arr = np.asarray(im)
    bg = (arr[..., 0] == 255) & (arr[..., 1] == 0) & (arr[..., 2] == 255)

    # Flood fill only removes background REACHABLE from the border, so
    # parchment enclosed by the dragon -- under the belly, between the legs --
    # survives as cream blobs. Those are safe to remove by colour, because the
    # artwork is saturated red/brown and the parchment is a desaturated cream:
    # the two do not overlap. Doing this as a second pass rather than instead
    # of the flood fill keeps the vignette handling.
    f = arr.astype(np.int16)
    mx = f.max(axis=2)
    mn = f.min(axis=2)
    sat = mx - mn
    enclosed = (mn > 150) & (sat < 55)      # bright and near-neutral => parchment
    return np.where(bg | enclosed, 0, 255).astype(np.uint8)


def despeckle(alpha: np.ndarray, min_px: int) -> np.ndarray:
    """Drop tiny opaque islands left behind by compression noise in the sheet."""
    solid = alpha >= 128
    h, w = solid.shape
    seen = np.zeros_like(solid, dtype=bool)
    out = alpha.copy()
    for sy in range(h):
        for sx in range(w):
            if not solid[sy, sx] or seen[sy, sx]:
                continue
            stack = [(sy, sx)]
            seen[sy, sx] = True
            blob = []
            while stack:
                y, x = stack.pop()
                blob.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(blob) < min_px:
                for y, x in blob:
                    out[y, x] = 0
    return out


def main() -> int:
    if not SHEET.exists():
        print(f"missing sheet: {SHEET}", file=sys.stderr)
        return 1

    sheet = np.asarray(Image.open(SHEET).convert("RGB"))
    h, w, _ = sheet.shape
    grid_h = (h - TITLE_H) // ROWS
    grid_w = w // COLS
    print(f"sheet {w}x{h}  cell {grid_w}x{grid_h}")

    cells = []
    for r in range(ROWS):
        for c in range(COLS):
            y0 = TITLE_H + r * grid_h
            y1 = y0 + grid_h - CAPTION_H
            x0, x1 = c * grid_w, (c + 1) * grid_w
            rgb = np.ascontiguousarray(sheet[y0:y1, x0:x1])
            a = flood_background(rgb)
            if SHADOW_TRIM:
                a[-SHADOW_TRIM:, :] = 0
            a = despeckle(a, MIN_BLOB)
            solid = a >= 128
            if solid.sum() < 500:
                print(f"  cell {r*COLS+c+1}: empty, skipped")
                cells.append(None)
                continue
            ys, xs = np.where(solid)
            cells.append((rgb, a, int(xs.min()), int(ys.min()),
                          int(xs.max()) + 1, int(ys.max()) + 1))

    valid = [c for c in cells if c is not None]
    if not valid:
        print("no frames extracted", file=sys.stderr)
        return 1

    ux0 = min(c[2] for c in valid)
    uy0 = min(c[3] for c in valid)
    ux1 = max(c[4] for c in valid)
    uy1 = max(c[5] for c in valid)
    cw, ch = int(ux1 - ux0), int(uy1 - uy0)
    print(f"union canvas: {cw}x{ch}")

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*"):
        old.unlink()

    manifest = {"canvas": [cw, ch], "frames": [], "source": SHEET.name}
    for i, cell in enumerate(cells):
        if cell is None:
            continue
        rgb, a, *_ = cell
        rgba = np.dstack([rgb[uy0:uy1, ux0:ux1], a[uy0:uy1, ux0:ux1]])
        name = f"walk_{i+1:02d}.png"
        Image.fromarray(rgba, "RGBA").save(OUT / name)
        manifest["frames"].append({
            "file": name,
            "solid_px": int((a[uy0:uy1, ux0:ux1] >= 128).sum()),
        })
        print(f"  {name}: solid={manifest['frames'][-1]['solid_px']:6d}")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nwrote {len(manifest['frames'])} frames -> {OUT}")

    n = len(manifest["frames"])
    contact = Image.new("RGBA", (cw * 4, ch * ((n + 3) // 4)), (30, 30, 40, 255))
    for idx, f in enumerate(manifest["frames"]):
        im = Image.open(OUT / f["file"])
        contact.alpha_composite(im, ((idx % 4) * cw, (idx // 4) * ch))
    contact.resize((contact.width // 2, contact.height // 2), Image.LANCZOS) \
        .save(r"C:\dev\digipet\art-test\frames-contact.png")
    print("contact sheet: art-test/frames-contact.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Slice a numbered walk-cycle contact sheet into aligned RGBA frames.

    python tools/slice_walk_sheet.py <sheet.png> [--cols 4] [--rows 3]

Written for a hand-drawn sheet: white background, one numbered cell per frame.
Three things it has to get right:

  * The background is keyed by FLOOD FILL from each cell's border, not by
    colour. That matters for a black cat on white: a plain white key would
    punch out the white eye ring and the pale paw pads, because those are the
    same colour as the background. Flood fill only removes white that is
    connected to the outside, so anything enclosed by the drawing survives.
  * Each cell carries a frame number in its corner. Rather than cropping it
    away by guesswork, only the LARGEST connected blob in the cell is kept --
    the cat is always far bigger than a digit.
  * Every frame is written on ONE shared canvas using the union bounding box,
    so the cat does not jitter as the cycle plays. Per-frame tight crops are
    the usual cause of a walk that bobs.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

OUT = Path(r"C:\dev\digipet\digipet-app\assets\frames")
DEBUG = Path(r"C:\dev\digipet\art-test")

FLOOD_TOL = 40      # how far from the seed colour still counts as background
FEATHER = 1         # px of alpha softening on the silhouette edge


def key_cell(rgb: np.ndarray) -> np.ndarray:
    """Alpha for one cell: 0 where background reachable from the border."""
    h, w, _ = rgb.shape
    im = Image.fromarray(rgb, "RGB")
    SENT = (255, 0, 255)
    seeds = []
    for x in range(0, w, 10):
        seeds += [(x, 0), (x, h - 1)]
    for y in range(0, h, 10):
        seeds += [(0, y), (w - 1, y)]
    for s in seeds:
        try:
            ImageDraw.floodfill(im, s, SENT, thresh=FLOOD_TOL)
        except Exception:
            pass
    arr = np.asarray(im)
    bg = (arr[..., 0] == 255) & (arr[..., 1] == 0) & (arr[..., 2] == 255)
    return ~bg


def largest_blob(mask: np.ndarray) -> np.ndarray:
    """Keep only the biggest connected region -- drops the frame number."""
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    sheet_path = Path(sys.argv[1])
    cols = int(sys.argv[sys.argv.index("--cols") + 1]) if "--cols" in sys.argv else 4
    rows = int(sys.argv[sys.argv.index("--rows") + 1]) if "--rows" in sys.argv else 3

    sheet = np.asarray(Image.open(sheet_path).convert("RGB"))
    H, W, _ = sheet.shape
    cw, ch = W // cols, H // rows
    print(f"sheet {W}x{H}  grid {cols}x{rows}  cell {cw}x{ch}")

    cells = []
    for r in range(rows):
        for c in range(cols):
            rgb = np.ascontiguousarray(sheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw])
            m = largest_blob(key_cell(rgb))
            if m.sum() < 500:
                print(f"  cell {r*cols+c+1}: empty, skipped")
                cells.append(None)
                continue
            ys, xs = np.where(m)
            cells.append((rgb, m, int(xs.min()), int(ys.min()),
                          int(xs.max()) + 1, int(ys.max()) + 1))

    valid = [c for c in cells if c is not None]
    if not valid:
        print("no frames found", file=sys.stderr)
        return 1

    ux0 = min(c[2] for c in valid)
    uy0 = min(c[3] for c in valid)
    ux1 = max(c[4] for c in valid)
    uy1 = max(c[5] for c in valid)
    fw, fh = int(ux1 - ux0), int(uy1 - uy0)
    print(f"union canvas {fw}x{fh}  ({len(valid)} frames)")

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()

    manifest = {"canvas": [fw, fh], "frames": [], "source": sheet_path.name}
    for i, cell in enumerate(cells):
        if cell is None:
            continue
        rgb, m, *_ = cell
        sub_rgb = rgb[uy0:uy1, ux0:ux1]
        sub_m = m[uy0:uy1, ux0:ux1]
        alpha = (sub_m * 255).astype(np.uint8)
        if FEATHER:
            # One-pixel soften so the silhouette does not alias harshly. The
            # hit mask thresholds at 128 regardless, so this cannot widen the
            # clickable region.
            a = alpha.astype(np.float32)
            blur = (a
                    + np.roll(a, 1, 0) + np.roll(a, -1, 0)
                    + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5.0
            alpha = np.where(sub_m, 255, blur.astype(np.uint8))
        rgba = np.dstack([sub_rgb, alpha])
        name = f"walk_{i+1:02d}.png"
        Image.fromarray(rgba, "RGBA").save(OUT / name)
        manifest["frames"].append({"file": name, "solid_px": int((alpha >= 128).sum())})
        print(f"  {name}: solid={manifest['frames'][-1]['solid_px']:6d}")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    DEBUG.mkdir(parents=True, exist_ok=True)
    n = len(manifest["frames"])
    contact = Image.new("RGBA", (fw * cols, fh * ((n + cols - 1) // cols)), (235, 235, 240, 255))
    for idx, f in enumerate(manifest["frames"]):
        contact.alpha_composite(Image.open(OUT / f["file"]),
                                ((idx % cols) * fw, (idx // cols) * fh))
    scale = min(1.0, 1500 / contact.width)
    contact.resize((int(contact.width * scale), int(contact.height * scale)), Image.LANCZOS) \
           .convert("RGB").save(DEBUG / "blackcat-contact.png")

    gif = []
    for f in manifest["frames"]:
        bg = Image.new("RGBA", (fw, fh), (235, 235, 240, 255))
        bg.alpha_composite(Image.open(OUT / f["file"]))
        gif.append(bg.convert("P", palette=Image.ADAPTIVE))
    gif[0].save(DEBUG / "blackcat-walk.gif", save_all=True, append_images=gif[1:],
                duration=100, loop=0, disposal=2)
    print(f"\nwrote {n} frames -> {OUT}")
    print("preview: art-test/blackcat-contact.png, art-test/blackcat-walk.gif")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

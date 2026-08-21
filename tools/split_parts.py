"""Cut one flat character drawing into rig parts, using a hand-painted colour map.

Separating parts by hand (lasso, cut to layer, repeat eight times) is slow and
fiddly. Painting eight rough colour blobs is fast and forgiving. This script
turns the latter into the former.

    python tools/split_parts.py prep <image.png>   # normalise + write a template
    python tools/split_parts.py split              # cut parts using the colour map

Two things it does that hand-cutting usually gets wrong:

  * Sloppy painting is fine. Any opaque pixel you did not paint over is
    assigned to the nearest painted region, so blobs only need to be roughly
    right in the middle of each part -- edges sort themselves out.
  * Occlusion gaps are filled. When a leg is cut out there is a hole in the
    body behind it, and that hole becomes visible the moment the leg swings.
    Each part is grown outward under its neighbours by smearing its own
    colours, so there is always material behind a moving joint.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"C:\dev\digipet")
SRC = ROOT / "assets" / "source"
PARTS = ROOT / "assets" / "parts"

# Final sprite width. The pet renders at this size, and CPU cost scales with
# surface area, so bigger is not free -- ~360px is a comfortable desktop pet.
TARGET_W = 360

# Colour key for the painted map. Chosen far apart in RGB so that soft brushes,
# antialiasing and JPEG-ish artefacts still land nearest the right one.
KEY = {
    "body":   (255, 0, 0),
    "head":   (0, 255, 0),
    "ear":    (0, 0, 255),
    "tail":   (255, 255, 0),
    "leg_fr": (255, 0, 255),
    "leg_fl": (0, 255, 255),
    "leg_br": (255, 128, 0),
    "leg_bl": (128, 0, 255),
}

# How far each part is grown under its neighbours, in final-sprite pixels.
# Legs need the most: they rotate furthest, so they expose the most body.
EXTEND = {
    "body": 8, "head": 10, "ear": 8, "tail": 12,
    "leg_fr": 20, "leg_fl": 20, "leg_br": 20, "leg_bl": 20,
}

# Who each part hangs from. Used both to place joints and to aim the skirt.
PARENT = {
    "body": None, "head": "body", "ear": "head", "tail": "body",
    "leg_fr": "body", "leg_fl": "body", "leg_br": "body", "leg_bl": "body",
}


def dilate(mask):
    """Grow a boolean mask by one pixel, 4-connected."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def nearest_label(labels, valid, max_iter=400):
    """Multi-source flood: every valid pixel takes the nearest painted label.

    This is what makes rough painting workable -- unpainted fur is pulled into
    whichever blob is closest, so you only have to be accurate in the middle of
    each part, not at its boundary.
    """
    out = labels.copy()
    todo = valid & (out < 0)
    for _ in range(max_iter):
        if not todo.any():
            break
        grown = out.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            shifted = np.roll(out, (dy, dx), axis=(0, 1))
            if dy == 1:
                shifted[0, :] = -1
            elif dy == -1:
                shifted[-1, :] = -1
            if dx == 1:
                shifted[:, 0] = -1
            elif dx == -1:
                shifted[:, -1] = -1
            take = (grown < 0) & (shifted >= 0)
            grown[take] = shifted[take]
        out = np.where(todo & (grown >= 0), grown, out)
        todo = valid & (out < 0)
    return out


def erode(mask, steps):
    """Shrink a boolean mask by `steps` pixels, 4-connected."""
    out = mask.copy()
    for _ in range(steps):
        keep = out.copy()
        keep[1:, :] &= out[:-1, :]
        keep[:-1, :] &= out[1:, :]
        keep[:, 1:] &= out[:, :-1]
        keep[:, :-1] &= out[:, 1:]
        out = keep
    return out


def smear(rgba, mask, steps, inset=4):
    """Grow a part outward, filling new pixels from its own INTERIOR colours.

    Used to build the material that hides behind a neighbouring part, so a
    rotating joint never reveals a hole.

    Seeding from the boundary is the obvious implementation and looks wrong:
    the boundary is the drawing's dark outline, so the skirt comes out as dark
    streaks radiating from every part. Seeding from a few pixels inside picks
    up fur colour instead, and the skirt reads as more of the animal.
    """
    rgb = rgba[..., :3].astype(np.float32)
    seed = erode(mask, inset)
    if not seed.any():
        seed = mask.copy()
    a = seed.copy()
    out_rgb = rgb.copy()
    for _ in range(steps):
        grown = dilate(a)
        new = grown & ~a
        if not new.any():
            break
        acc = np.zeros_like(out_rgb)
        cnt = np.zeros(a.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh_rgb = np.roll(out_rgb, (dy, dx), axis=(0, 1))
            sh_a = np.roll(a, (dy, dx), axis=(0, 1))
            acc += sh_rgb * sh_a[..., None]
            cnt += sh_a
        cnt = np.maximum(cnt, 1e-6)
        filled = acc / cnt[..., None]
        out_rgb[new] = filled[new]
        a = grown
    out = np.zeros_like(rgba)
    out[..., :3] = out_rgb.astype(np.uint8)
    # Alpha covers the real part plus the requested skirt, regardless of how
    # far the colour fill happened to travel.
    full = mask.copy()
    for _ in range(steps):
        full = dilate(full)
    out[..., 3] = np.where(full, 255, 0)
    return out


def feather_seam(sel, valid, steps=6):
    """Alpha ramp from 0 at a part's cut edge to 1 a few pixels inside.

    Only edges shared with ANOTHER part are softened; the character's real
    silhouette keeps its original alpha. Without this the cut runs straight
    through the drawing's own dark outline, and the severed outline shows as
    hard diagonal seams across the body once the part moves.
    """
    seam = dilate(valid & ~sel) & sel
    ramp = np.full(sel.shape, -1.0, np.float32)
    ramp[seam] = 0.0
    cur = seam.copy()
    for i in range(1, steps + 1):
        cur = dilate(cur) & sel
        take = cur & (ramp < 0)
        ramp[take] = i / steps
    ramp[sel & (ramp < 0)] = 1.0
    ramp[~sel] = 1.0
    return np.clip(ramp, 0.0, 1.0)


def cmd_prep(path):
    im = Image.open(path).convert("RGBA")
    a = np.asarray(im)
    solid = a[..., 3] > 24
    if not solid.any():
        sys.exit("image has no opaque pixels")
    ys, xs = np.where(solid)
    im = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    scale = TARGET_W / im.width
    size = (TARGET_W, max(1, round(im.height * scale)))
    im = im.resize(size, Image.LANCZOS)

    # This generator exports a maximum alpha of 254; lift the solid interior to
    # a true 255 so premultiplication is exact and the hit-mask threshold is
    # unambiguous.
    arr = np.asarray(im).copy()
    arr[..., 3] = np.where(arr[..., 3] >= 250, 255, arr[..., 3])
    im = Image.fromarray(arr, "RGBA")

    SRC.mkdir(parents=True, exist_ok=True)
    im.save(SRC / "cat.png")
    print(f"wrote {SRC / 'cat.png'}  ({im.width}x{im.height})")

    # Paint template: the cat faded on white, so painted blobs stay readable.
    tpl = Image.new("RGBA", im.size, (255, 255, 255, 255))
    faded = arr.copy()
    faded[..., 3] = (faded[..., 3] * 0.35).astype(np.uint8)
    tpl.alpha_composite(Image.fromarray(faded, "RGBA"))
    tpl.convert("RGB").save(SRC / "cat_template.png")
    print(f"wrote {SRC / 'cat_template.png'}  <- paint your colour map over this")

    print("\ncolour key (paint solid blobs, roughly is fine):")
    for name, c in KEY.items():
        print(f"  {name:8} rgb{c}")
    print(f"\nSave the painted layer alone (no cat under it) as:\n  {SRC / 'cat_mask.png'}")
    print("Then: python tools/split_parts.py split")


def joint_between(labels, a_idx, b_idx):
    """Where two parts meet: the centroid of their shared border.

    Far better than guessing from a bounding box, which is what a naive rig
    does -- this finds the actual hip, shoulder, neck or tail base, because it
    looks at where the painted regions genuinely touch.
    """
    a = labels == a_idx
    b = labels == b_idx
    if not a.any() or not b.any():
        return None
    seam = dilate(a) & b
    if not seam.any():
        seam = dilate(dilate(a)) & b
    if not seam.any():
        return None
    ys, xs = np.where(seam)
    return [int(round(xs.mean())), int(round(ys.mean()))]


def disc(shape, centre, radius):
    """Boolean disc, used to keep a skirt local to its joint."""
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    return (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 <= radius * radius


def cmd_split():
    cat_p, mask_p = SRC / "cat.png", SRC / "cat_mask.png"
    if not cat_p.exists():
        sys.exit(f"missing {cat_p} -- run `prep` first")
    if not mask_p.exists():
        sys.exit(f"missing {mask_p} -- paint the colour map over cat_template.png")

    cat = np.asarray(Image.open(cat_p).convert("RGBA")).copy()
    mask = Image.open(mask_p).convert("RGB")
    if mask.size != (cat.shape[1], cat.shape[0]):
        print(f"resizing mask {mask.size} -> {(cat.shape[1], cat.shape[0])}")
        mask = mask.resize((cat.shape[1], cat.shape[0]), Image.NEAREST)
    m = np.asarray(mask).astype(np.int16)

    names = list(KEY)
    cols = np.array([KEY[n] for n in names], np.int16)

    # Nearest key colour, but only where the painter actually put ink: white
    # and near-white are treated as unpainted.
    d = np.linalg.norm(m[:, :, None, :] - cols[None, None, :, :], axis=3)
    best = d.argmin(axis=2)
    painted = d.min(axis=2) < 110
    near_white = (m.min(axis=2) > 200)
    painted &= ~near_white

    labels = np.where(painted, best, -1).astype(np.int16)
    valid = cat[..., 3] > 24
    labels = nearest_label(labels, valid)

    PARTS.mkdir(parents=True, exist_ok=True)
    for old in PARTS.glob("*.png"):
        old.unlink()

    h, w = valid.shape
    idx = {n: i for i, n in enumerate(names)}

    # Joints first: they position the rig AND aim each skirt.
    joints = {}
    for name in names:
        par = PARENT.get(name)
        if par is None or name not in idx or par not in idx:
            continue
        j = joint_between(labels, idx[name], idx[par])
        if j is None:
            # A part can fail to touch its parent -- here the near foreleg is
            # separated from the body by the chest fur. Fall back to the top
            # centre of the part's own mass, which is where a limb hinges.
            ys, xs = np.where(valid & (labels == idx[name]))
            if len(xs):
                top = ys.min()
                band = xs[ys < top + 6]
                j = [int(round(band.mean())), int(top + 3)]
        if j:
            joints[name] = j
    # The root pivots about its own centre of mass.
    if "body" in idx:
        by, bx = np.where(valid & (labels == idx["body"]))
        if len(bx):
            joints["body"] = [int(round(bx.mean())), int(round(by.mean()))]

    written = 0
    for i, name in enumerate(names):
        sel = valid & (labels == i)
        n = int(sel.sum())
        if n < 200:
            print(f"  {name:8} -- no region painted, skipped")
            continue
        ext = EXTEND.get(name, 12)
        part = np.zeros_like(cat)
        part[sel] = cat[sel]
        part[..., 3] = np.where(sel, cat[..., 3], 0)
        grown = smear(part, sel, ext + 6)

        # Confine the skirt to a disc around the joint. Growing in every
        # direction produced a pale halo around every part -- the cat looked
        # like a stack of overlapping cards. Hidden material is only ever
        # needed near the pivot.
        if name in joints:
            keep = disc((h, w), joints[name], ext * 2.2)
            ga = grown[..., 3] > 0
            grown[..., 3] = np.where(ga & (keep | sel), 255, 0).astype(np.uint8)

        # Keep the original pixels exactly; only the skirt is synthetic.
        final = grown.copy()
        final[sel] = cat[sel]
        # Soften only the cut edges, so parts blend into each other instead of
        # showing the severed outline as a hard line.
        ramp = feather_seam(sel, valid, 6)
        final[..., 3] = (final[..., 3].astype(np.float32) * ramp).astype(np.uint8)
        Image.fromarray(final, "RGBA").save(PARTS / f"{name}.png")
        print(f"  {name:8} {n:7d} px  +{ext}px skirt  joint={joints.get(name)}")
        written += 1

    import json
    (PARTS / "parts_meta.json").write_text(json.dumps(
        {"canvas": [int(w), int(h)], "joints": joints, "parent": PARENT}, indent=2))
    print(f"\nwrote {written} parts + parts_meta.json to {PARTS}  ({w}x{h})")
    print("next: python tools/rig.py init")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "prep" and len(sys.argv) > 2:
        cmd_prep(sys.argv[2])
    elif cmd == "split":
        cmd_split()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

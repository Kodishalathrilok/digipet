"""Turn the hand-made fetch frames into a registered sprite clip.

The frames in `filefetching sequence/` are the source of truth for the
animation and are never redrawn, reordered, skipped or duplicated here. Two
things do have to be done to them before they can be a sprite clip:

**Key the paper.** They are RGB on white, and the renderer is a Win32 layered
window where alpha 0 means "not there" for both compositing and hit-testing.
Colour alone cannot separate cat from paper -- the cat is white too -- so the
same edge flood-fill with gap-sealing used for the resting pose is applied here.

**Register them.** Each frame was generated independently, so nothing lines up.
Frames 11 and 12 put the portal ~370px left of where the other seventeen put it.
Every frame is therefore translated -- and only translated -- so the portal lands
in the same place throughout. No frame is scaled relative to another and no pixel
is altered; the only thing chosen is where each frame sits on the shared canvas,
which a sprite sheet needs regardless.

    python tools/build_fetch_clip.py
"""

import json
import os
import sys
from collections import deque

from PIL import Image, ImageFilter

SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "filefetching sequence")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "digipet-app", "assets", "frames")

# The cat's width in the finished sprite. Matches the resting pose, so the
# animation's first frame and the resting cat are the same size.
CAT_WIDTH = 115
# Frames 1..SPLIT are the cat going into the portal; the rest is it coming back.
# Frame 12 is the portal standing alone with the cat fully inside, and 13 is its
# head reappearing with the file, so the leg ends at 12.
SPLIT = 12
FPS = 10
# Gap in the linework to bridge when sealing, in source pixels.
SEAL = 4
TOL = 26


def key(im):
    """Make the paper transparent, leaving the drawing untouched."""
    im = im.convert("RGBA")
    w, h = im.size
    px = im.load()
    corners = [px[0, 0], px[w - 1, 0], px[0, h - 1], px[w - 1, h - 1]]
    paper = tuple(sum(c[i] for c in corners) // 4 for i in range(3))

    ink = Image.new("L", (w, h), 0)
    ip = ink.load()
    for y in range(h):
        for x in range(w):
            r, g, b, _ = px[x, y]
            if (
                abs(r - paper[0]) > TOL
                or abs(g - paper[1]) > TOL
                or abs(b - paper[2]) > TOL
            ):
                ip[x, y] = 255

    sealed = ink.filter(ImageFilter.MaxFilter(2 * SEAL + 1))
    sp = sealed.load()

    seen = bytearray(w * h)
    q = deque()

    def push(x, y):
        if not seen[y * w + x] and sp[x, y] == 0:
            seen[y * w + x] = 1
            q.append((x, y))

    for x in range(w):
        push(x, 0)
        push(x, h - 1)
    for y in range(h):
        push(0, y)
        push(w - 1, y)
    while q:
        x, y = q.popleft()
        if x > 0:
            push(x - 1, y)
        if x + 1 < w:
            push(x + 1, y)
        if y > 0:
            push(x, y - 1)
        if y + 1 < h:
            push(x, y + 1)

    bg = Image.new("L", (w, h), 0)
    bp = bg.load()
    for y in range(h):
        for x in range(w):
            if seen[y * w + x]:
                bp[x, y] = 255

    # Grow the background back to the true ink edge, so the seal does not eat a
    # halo out of the drawing.
    for _ in range(SEAL + 1):
        bg = bg.filter(ImageFilter.MaxFilter(3))
        bp = bg.load()
        for y in range(h):
            for x in range(w):
                if bp[x, y] and ip[x, y]:
                    bp[x, y] = 0

    for y in range(h):
        for x in range(w):
            if bp[x, y]:
                px[x, y] = (255, 255, 255, 0)
    return im


def portal_box(im):
    """Where the portal is, or None.

    The portal is a large filled ellipse and the cat is thin linework, so
    eroding the dark mask hard leaves only the portal.
    """
    small = im.convert("L").resize((im.width // 3, im.height // 3))
    dark = small.point(lambda v: 255 if v < 90 else 0)
    solid = dark.filter(ImageFilter.MinFilter(9))
    bb = solid.getbbox()
    return tuple(v * 3 for v in bb) if bb else None


def main():
    files = sorted(f for f in os.listdir(SRC_DIR) if f.lower().endswith(".png"))
    if not files:
        sys.exit(f"no frames in {SRC_DIR}")
    print(f"{len(files)} frames from {os.path.normpath(SRC_DIR)}\n")

    keyed, portals = [], []
    for i, f in enumerate(files, 1):
        im = key(Image.open(os.path.join(SRC_DIR, f)))
        pb = portal_box(im)
        keyed.append(im)
        portals.append(pb)
        if pb:
            print(f"  {i:2}. {im.size}  portal centre x={(pb[0]+pb[2])//2:5} y={(pb[1]+pb[3])//2:5}")
        else:
            print(f"  {i:2}. {im.size}  no portal (rest pose)")

    # Reference: the median portal centre of the frames that have one.
    have = [p for p in portals if p]
    ref_x = sorted((p[0] + p[2]) // 2 for p in have)[len(have) // 2]
    ref_y = sorted((p[1] + p[3]) // 2 for p in have)[len(have) // 2]
    print(f"\nreference portal centre: ({ref_x},{ref_y})")

    # Frame 1 has no portal, so it is aligned on its own content against the
    # next frame's content instead -- the cat has not moved between them.
    offsets = []
    for i, pb in enumerate(portals):
        if pb:
            offsets.append((ref_x - (pb[0] + pb[2]) // 2, ref_y - (pb[1] + pb[3]) // 2))
        else:
            offsets.append(None)
    for i, off in enumerate(offsets):
        if off is None:
            nxt = next(j for j in range(i + 1, len(offsets)) if offsets[j])
            a, b = keyed[i].getbbox(), keyed[nxt].getbbox()
            ox, oy = offsets[nxt]
            # Match the cat's left/bottom, which is the part both frames share.
            offsets[i] = (b[0] + ox - a[0], b[3] + oy - a[3])
            print(f"frame {i+1} aligned on content: offset {offsets[i]}")

    # A canvas big enough for every translated frame.
    boxes = []
    for im, (ox, oy) in zip(keyed, offsets):
        bb = im.getbbox()
        boxes.append((bb[0] + ox, bb[1] + oy, bb[2] + ox, bb[3] + oy))
    ux0 = min(b[0] for b in boxes)
    uy0 = min(b[1] for b in boxes)
    ux1 = max(b[2] for b in boxes)
    uy1 = max(b[3] for b in boxes)
    cw, ch = ux1 - ux0, uy1 - uy0
    print(f"union canvas: {cw}x{ch}")

    # Scale so the cat -- measured on frame 1, which is the cat alone -- comes
    # out the same width as the resting pose.
    cat_bb = keyed[0].getbbox()
    scale = CAT_WIDTH / (cat_bb[2] - cat_bb[0])
    out_w, out_h = max(1, round(cw * scale)), max(1, round(ch * scale))
    print(f"scale {scale:.4f} -> sprite {out_w}x{out_h}")

    os.makedirs(OUT_DIR, exist_ok=True)
    for i, (im, (ox, oy)) in enumerate(zip(keyed, offsets), 1):
        canvas = Image.new("RGBA", (cw, ch), (255, 255, 255, 0))
        canvas.alpha_composite(im, (ox - ux0, oy - uy0))
        out = canvas.resize((out_w, out_h), Image.LANCZOS)
        # Any non-zero alpha is solid to the mouse, so drop the faintest pixels
        # rather than leave an invisible clickable halo.
        o = out.load()
        for y in range(out_h):
            for x in range(out_w):
                r, g, b, a = o[x, y]
                if a < 24:
                    o[x, y] = (r, g, b, 0)
        out.save(os.path.join(OUT_DIR, f"fetch_{i:02d}.png"), "PNG", optimize=True)
        if i == 1:
            # Frame 1 is the cat alone: it is the resting pose, already in the
            # clip's coordinate frame, so rest and the clip's first frame are
            # the same pixels in the same place.
            out.save(os.path.join(OUT_DIR, "rest_01.png"), "PNG", optimize=True)
            cb = out.getbbox()
            anchor = ((cb[0] + cb[2]) // 2, cb[1])

    manifest = {
        "canvas": [out_w, out_h],
        "fps": FPS,
        "clips": {
            "rest": {"frames": ["rest_01.png"]},
            "fetch": {
                "frames": [f"fetch_{i:02d}.png" for i in range(1, len(files) + 1)],
                # Where the cat is inside the portal: the end of leg one.
                "split": SPLIT,
            },
        },
        # Where the cat's head sits in the canvas. The canvas now holds the
        # portal too, so the middle of the canvas is not the middle of the cat.
        "cat_anchor": list(anchor),
        "source": "filefetching sequence/ (19 frames, timestamp order)",
    }
    with open(os.path.join(OUT_DIR, "clips.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nwrote {len(files)} fetch frames + rest_01.png + clips.json")
    print(f"cat anchor: {anchor}")


if __name__ == "__main__":
    main()

"""Turn the hand-made sheets into one registered sprite bank.

Three sequences, drawn separately:

    filefetching sequence/  19 loose frames  cat walks into a portal, returns
    thinking sequence/      1 strip, 4 cells cat tilts its head, question marks
    sleepy sequence/        1 grid, 4x3      yawn, stretch, curl up asleep

None of the artwork is redrawn, reordered, skipped or duplicated. What this
does is the preparation a sprite bank needs and a drawing does not have:

**Key the paper.** The renderer is a Win32 layered window, where alpha 0 means
"not there" for both compositing and hit-testing. The fetch and sleepy sheets
are RGB on white, and the cat is white too, so colour cannot separate them --
the fill starts at the border and is stopped by the ink, with the linework
dilated first to seal the gaps a hand-drawn outline leaves.

**Register everything.** Each sheet was generated independently, so nothing
lines up. Frames are translated -- only translated -- onto one shared canvas.
Every clip must share that canvas: the frames are preloaded DIB sections that
the render loop indexes directly, so a mismatch makes the cat jump whenever a
clip changes and puts the hit mask out of step with what is drawn.

The anchor that makes the clips agree with each other: **frame 1 of the fetch,
thinking and sleepy sheets is the same neutral sitting cat**, so each clip is
offset to land its own first frame where the resting pose sits.

    python tools/build_clips.py
"""

import json
import os
import sys
from collections import deque

from PIL import Image, ImageFilter

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
OUT_DIR = os.path.join(ROOT, "digipet-app", "assets", "frames")

CAT_WIDTH = 115  # the sitting cat's width in the finished sprite
TOL = 26
SEAL = 4

# Frames 1..SPLIT are the cat going into the portal; the rest is it returning.
# Frame 12 is the portal alone with the cat inside, 13 its head reappearing.
FETCH_SPLIT = 12


# ----------------------------------------------------------------- keying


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
            r, g, b, a = px[x, y]
            if a < 8:
                continue  # already transparent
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
    """The portal, found by eroding away the cat's thin linework."""
    small = im.convert("L").resize((im.width // 3, im.height // 3))
    dark = small.point(lambda v: 255 if v < 90 else 0)
    solid = dark.filter(ImageFilter.MinFilter(9))
    bb = solid.getbbox()
    return tuple(v * 3 for v in bb) if bb else None


def drop_small_blobs(im, keep_ratio=0.02):
    """Remove everything much smaller than the largest shape.

    A grid cell catches fragments of its neighbours, and the fill cannot reach
    a pocket of background walled off by the cell edge, so both survive keying.
    Both are tiny next to the cat. Deliberately a ratio and not "keep the
    biggest": the fetch frames have a portal beside the cat and the thinking
    frames have question marks beside the head, and those must survive.
    """
    a = im.getchannel("A")
    w, h = im.size
    ap = a.load()
    seen = bytearray(w * h)
    blobs = []
    for sy in range(h):
        for sx in range(w):
            if seen[sy * w + sx] or ap[sx, sy] < 24:
                continue
            q = deque([(sx, sy)])
            seen[sy * w + sx] = 1
            cells = []
            while q:
                x, y = q.popleft()
                cells.append((x, y))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if (
                        0 <= nx < w
                        and 0 <= ny < h
                        and not seen[ny * w + nx]
                        and ap[nx, ny] >= 24
                    ):
                        seen[ny * w + nx] = 1
                        q.append((nx, ny))
            blobs.append(cells)
    if not blobs:
        return im
    biggest = max(len(b) for b in blobs)
    px = im.load()
    dropped = 0
    for b in blobs:
        if len(b) < biggest * keep_ratio:
            dropped += 1
            for x, y in b:
                px[x, y] = (255, 255, 255, 0)
    return im


def cat_box(im):
    """The cat's bounding box, ignoring the portal.

    The portal is a large filled dark ellipse and the cat is white with a thin
    dark outline, so the cat is the largest shape that is not mostly dark.
    Returns None where no cat is drawn at all -- the two frames that are portal
    alone, with the cat inside it.
    """
    a = im.getchannel("A")
    w, h = im.size
    ap = a.load()
    px = im.load()
    seen = bytearray(w * h)
    best = None
    for sy in range(h):
        for sx in range(w):
            if seen[sy * w + sx] or ap[sx, sy] < 24:
                continue
            q = deque([(sx, sy)])
            seen[sy * w + sx] = 1
            n = dark = 0
            x0 = x1 = sx
            y0 = y1 = sy
            while q:
                x, y = q.popleft()
                n += 1
                x0, x1 = min(x0, x), max(x1, x)
                y0, y1 = min(y0, y), max(y1, y)
                r, g, b, _ = px[x, y]
                if r + g + b < 260:
                    dark += 1
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if (
                        0 <= nx < w
                        and 0 <= ny < h
                        and not seen[ny * w + nx]
                        and ap[nx, ny] >= 24
                    ):
                        seen[ny * w + nx] = 1
                        q.append((nx, ny))
            if n < 200 or dark / n >= 0.55:
                continue  # too small to be the cat, or it is the portal
            if best is None or n > best[0]:
                best = (n, (x0, y0, x1 + 1, y1 + 1))
    return best[1] if best else None


BASELINE_TOLERANCE = 12
"""How far a frame's lowest cat pixel may sit from the ground line.

Not zero. The cat crouches and leaps in the middle of the fetch, and its lowest
drawn pixel is then a belly rather than a foot -- that is the animation, and
forcing it flat would delete the leap. What the tolerance catches is a whole
clip sliding off the line, which is the failure this pass was about.
"""


def baselines_of(frames):
    """Each frame's lowest cat pixel, or None where the cat is not drawn."""
    out = []
    for f in frames:
        b = cat_box(f)
        out.append(b[3] if b else None)
    return out


def content_box(im, min_area=80):
    """Remove stray keyed-out flecks so a bbox is not thrown off by noise."""
    a = im.getchannel("A").point(lambda v: 255 if v > 24 else 0)
    # A cheap open: erode then dilate kills isolated specks, keeps the drawing.
    cleaned = a.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    bb = cleaned.getbbox()
    return bb


# ------------------------------------------------------------ sheet loading


def load_fetch():
    d = os.path.join(ROOT, "filefetching sequence")
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(".png"))
    frames = [key(Image.open(os.path.join(d, f))) for f in files]
    print(f"fetch:    {len(frames)} loose frames")
    return frames


def load_thinking():
    d = os.path.join(ROOT, "thinking sequence")
    f = sorted(g for g in os.listdir(d) if g.lower().endswith(".png"))[0]
    sheet = Image.open(os.path.join(d, f)).convert("RGBA")
    w, h = sheet.size
    n = 4
    cw = w // n
    frames = []
    for i in range(n):
        cell = sheet.crop((i * cw, 0, (i + 1) * cw, h))
        # This sheet already carries real alpha, so it only needs the same
        # faint-pixel cleanup the others get.
        frames.append(cell)
    print(f"thinking: {n} cells of {cw}x{h} from one strip")
    return frames


def load_sleepy():
    """Twelve poses found as shapes, not sliced from a grid.

    The drawings do not sit on a rigid 4x3 lattice -- they overflow their
    nominal cells and are loosely placed -- so cutting fixed rectangles chopped
    legs off, let neighbours bleed in, and walled off pockets of background that
    the border fill could then never reach. Keying the whole sheet once and
    taking each cat as a connected shape sidesteps all three: the numbers
    printed under each pose fall out as small separate blobs.
    """
    d = os.path.join(ROOT, "sleepy sequence")
    f = sorted(g for g in os.listdir(d) if g.lower().endswith(".png"))[0]
    sheet = key(Image.open(os.path.join(d, f)))
    w, h = sheet.size

    ap = sheet.getchannel("A").load()
    seen = bytearray(w * h)
    blobs = []
    for sy in range(h):
        for sx in range(w):
            if seen[sy * w + sx] or ap[sx, sy] < 24:
                continue
            q = deque([(sx, sy)])
            seen[sy * w + sx] = 1
            x0 = x1 = sx
            y0 = y1 = sy
            n = 0
            while q:
                x, y = q.popleft()
                n += 1
                x0, x1 = min(x0, x), max(x1, x)
                y0, y1 = min(y0, y), max(y1, y)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if (
                        0 <= nx < w
                        and 0 <= ny < h
                        and not seen[ny * w + nx]
                        and ap[nx, ny] >= 24
                    ):
                        seen[ny * w + nx] = 1
                        q.append((nx, ny))
            blobs.append((n, x0, y0, x1 + 1, y1 + 1))

    blobs.sort(reverse=True)
    cats = blobs[:12]
    if len(cats) < 12:
        sys.exit(f"only found {len(cats)} shapes in the sleepy sheet")
    smallest = cats[-1][0]
    rejected = blobs[12][0] if len(blobs) > 12 else 0
    print(
        f"sleepy:   12 shapes found (smallest kept {smallest}px, "
        f"largest rejected {rejected}px -- the printed numbers)"
    )

    # Reading order: group into rows by vertical overlap, then left to right.
    cats.sort(key=lambda b: b[2])
    rows, cur = [], [cats[0]]
    for b in cats[1:]:
        if b[2] < cur[-1][2] + (cur[-1][4] - cur[-1][2]) * 0.5:
            cur.append(b)
        else:
            rows.append(cur)
            cur = [b]
    rows.append(cur)
    ordered = []
    for r in rows:
        ordered.extend(sorted(r, key=lambda b: b[1]))

    return [sheet.crop((b[1], b[2], b[3], b[4])) for b in ordered]


# --------------------------------------------------------------- alignment


def align_on_portal(frames):
    """Fetch: line the portal up, since that is what must not move."""
    boxes = [portal_box(f) for f in frames]
    have = [b for b in boxes if b]
    ref_x = sorted((b[0] + b[2]) // 2 for b in have)[len(have) // 2]
    ref_y = sorted((b[1] + b[3]) // 2 for b in have)[len(have) // 2]
    offs = []
    for b in boxes:
        offs.append(
            (ref_x - (b[0] + b[2]) // 2, ref_y - (b[1] + b[3]) // 2) if b else None
        )
    # The first frame is the cat alone, so it aligns on its own content against
    # the next frame instead.
    for i, o in enumerate(offs):
        if o is None:
            nxt = next(j for j in range(i + 1, len(offs)) if offs[j])
            a, b2 = frames[i].getbbox(), frames[nxt].getbbox()
            ox, oy = offs[nxt]
            offs[i] = (b2[0] + ox - a[0], b2[3] + oy - a[3])

    # Lining the portal up leaves the *cat's* feet drifting, because the source
    # frames do not agree about where the cat stands relative to the portal.
    # Measured across this clip that drift was 35px, and the closing frames sat
    # 28px below the resting pose -- so the cat sank as it walked back, then
    # snapped up the moment the clip ended.
    #
    # So the portal alignment is corrected by the cat's own baseline, on the
    # frames where the cat is plainly standing or sitting on the ground. It is
    # airborne or inside the portal for the middle of the clip, where its lowest
    # drawn pixel means nothing, so those corrections are interpolated between
    # the grounded frames on either side. That keeps the portal moving smoothly
    # instead of jerking, and costs nothing where the cat cannot be seen anyway.
    boxes = [cat_box(f) for f in frames]
    ref = boxes[0]
    if ref is None:
        return offs
    ref_h = ref[3] - ref[1]
    target = ref[3] + offs[0][1]

    known = {}
    for i, b in enumerate(boxes):
        if b is None:
            continue
        # Upright and on the ground: a leaping or half-swallowed cat is much
        # shorter than a sitting one, and must not be dragged onto the line.
        if (b[3] - b[1]) >= ref_h * 0.85:
            known[i] = target - (b[3] + offs[i][1])
    if not known:
        return offs

    ks = sorted(known)
    fixed = []
    for i in range(len(offs)):
        if i in known:
            dy = known[i]
        else:
            before = [k for k in ks if k < i]
            after = [k for k in ks if k > i]
            if before and after:
                a, b2 = before[-1], after[0]
                t = (i - a) / (b2 - a)
                dy = round(known[a] + (known[b2] - known[a]) * t)
            else:
                dy = known[ks[0] if not before else ks[-1]]
        fixed.append((offs[i][0], offs[i][1] + dy))

    grounded = ", ".join(str(k + 1) for k in ks)
    print(f"  fetch: baseline corrected on grounded frames {grounded}; rest interpolated")
    return fixed


def align_on_ground(frames):
    """Thinking and sleepy: the cat keeps its feet on one line.

    Bottom edge and horizontal centre. A stretching cat is much wider than a
    sitting one, so centring on the bounding box alone would slide it; the
    ground line is the part that genuinely does not move.
    """
    def footing(f):
        """Centre and ground line of the cat's lower body.

        Only the bottom of the drawing is used. The question marks float above
        the head and change in number from frame to frame, so including them in
        the bounding box slides the cat sideways as they accumulate.
        """
        b = content_box(f)
        lower = f.crop((b[0], b[1] + int((b[3] - b[1]) * 0.45), b[2], b[3]))
        lb = lower.getchannel("A").point(lambda v: 255 if v > 24 else 0).getbbox()
        if not lb:
            return ((b[0] + b[2]) // 2, b[3])
        return (b[0] + (lb[0] + lb[2]) // 2, b[3])

    feet = [footing(f) for f in frames]
    rcx, rby = feet[0]
    return [(rcx - cx, rby - by) for cx, by in feet]


def main():
    clips = {}
    clips["fetch"] = (load_fetch(), FETCH_SPLIT)
    clips["thinking"] = (load_thinking(), None)
    clips["sleepy"] = (load_sleepy(), None)

    # Each sheet was drawn at its own resolution -- the fetch frames are 1254px
    # square, the sleepy cells barely 384 -- so the cats arrive at wildly
    # different sizes. Normalise per clip, measured on the one pose all three
    # sheets share: the neutral sitting cat of their first frame. This scales a
    # whole clip uniformly; it never resizes one frame against another.
    ref_w = None
    for name in ("fetch", "thinking", "sleepy"):
        frames = clips[name][0]
        b = content_box(frames[0])
        cat_w = b[2] - b[0]
        if ref_w is None:
            ref_w = cat_w
            continue
        k = ref_w / cat_w
        if abs(k - 1.0) > 0.01:
            clips[name] = (
                [
                    f.resize((max(1, round(f.width * k)), max(1, round(f.height * k))), Image.LANCZOS)
                    for f in frames
                ],
                clips[name][1],
            )
            print(f"  {name}: cat was {cat_w}px, scaled x{k:.3f} to match {ref_w}px")

    offsets = {
        "fetch": align_on_portal(clips["fetch"][0]),
        "thinking": align_on_ground(clips["thinking"][0]),
        "sleepy": align_on_ground(clips["sleepy"][0]),
    }

    # Each clip's own first frame is the same sitting cat, so line every clip up
    # by where that frame's cat lands. This is what stops the cat jumping when
    # one clip hands over to another.
    ref_cat = None
    for name in ("fetch", "thinking", "sleepy"):
        frames = clips[name][0]
        ox, oy = offsets[name][0]
        b = content_box(frames[0])
        placed = ((b[0] + b[2]) // 2 + ox, b[3] + oy)
        if ref_cat is None:
            ref_cat = placed
        else:
            dx, dy = ref_cat[0] - placed[0], ref_cat[1] - placed[1]
            offsets[name] = [(o[0] + dx, o[1] + dy) for o in offsets[name]]
            print(f"  {name}: shifted {dx},{dy} to match the resting cat")

    # One canvas big enough for every translated frame of every clip.
    boxes = []
    for name, (frames, _) in clips.items():
        for f, (ox, oy) in zip(frames, offsets[name]):
            b = f.getbbox()
            if b:
                boxes.append((b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy))
    ux0 = min(b[0] for b in boxes)
    uy0 = min(b[1] for b in boxes)
    ux1 = max(b[2] for b in boxes)
    uy1 = max(b[3] for b in boxes)
    cw, ch = ux1 - ux0, uy1 - uy0

    # Scale from the sitting cat, so it stays the size it is today whatever the
    # canvas has to grow to.
    sit = content_box(clips["fetch"][0][0])
    scale = CAT_WIDTH / (sit[2] - sit[0])
    out_w, out_h = max(1, round(cw * scale)), max(1, round(ch * scale))
    print(f"\nshared canvas {cw}x{ch} -> sprite {out_w}x{out_h}  (scale {scale:.4f})")

    os.makedirs(OUT_DIR, exist_ok=True)
    for old in os.listdir(OUT_DIR):
        if old.endswith(".png") or old == "clips.json":
            os.remove(os.path.join(OUT_DIR, old))

    manifest_clips = {}
    anchor = None
    for name, (frames, split) in clips.items():
        names = []
        outs = []
        for i, (f, (ox, oy)) in enumerate(zip(frames, offsets[name]), 1):
            canvas = Image.new("RGBA", (cw, ch), (255, 255, 255, 0))
            canvas.alpha_composite(f, (ox - ux0, oy - uy0))
            out = canvas.resize((out_w, out_h), Image.LANCZOS)
            o = out.load()
            for y in range(out_h):
                for x in range(out_w):
                    r, g, b, a = o[x, y]
                    if a < 24:
                        o[x, y] = (r, g, b, 0)
            fn = f"{name}_{i:02d}.png"
            out.save(os.path.join(OUT_DIR, fn), "PNG", optimize=True)
            names.append(fn)
            if name == "fetch" and i == 1:
                out.save(os.path.join(OUT_DIR, "rest_01.png"), "PNG", optimize=True)
                cb = out.getbbox()
                anchor = ((cb[0] + cb[2]) // 2, cb[1])
            outs.append(out)
        spec = {"frames": names, "baselines": baselines_of(outs)}
        if split:
            spec["split"] = split
        manifest_clips[name] = spec
        print(f"  {name}: {len(names)} frames")

    manifest_clips["rest"] = {
        "frames": ["rest_01.png"],
        "baselines": manifest_clips["fetch"]["baselines"][:1],
    }

    # The ground line every clip is registered against. Recorded so it is an
    # asserted property of the shipped frames rather than something that was
    # checked by eye once: a rebuild that breaks registration writes the broken
    # numbers here, and the Rust test reads them back and fails.
    ground = manifest_clips["rest"]["baselines"][0]
    for name, spec in manifest_clips.items():
        for i, b in enumerate(spec["baselines"], 1):
            if b is not None and abs(b - ground) > BASELINE_TOLERANCE:
                print(f"  !! {name} frame {i} baseline {b}, ground {ground}")

    manifest = {
        "canvas": [out_w, out_h],
        "fps": 10,
        # Slower than the fetch on purpose: a head tilt held while the cat waits
        # for an answer should read as patient, not busy.
        "clip_fps": {"thinking": 3, "sleepy": 4},
        "loop": ["thinking"],
        "clips": manifest_clips,
        "cat_anchor": list(anchor),
        "cat_baseline": ground,
        "source": "filefetching / thinking / sleepy sequences",
    }
    with open(os.path.join(OUT_DIR, "clips.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    total = sum(len(c["frames"]) for c in manifest_clips.values())
    print(f"\nwrote {total} frames + clips.json   cat anchor {anchor}")


if __name__ == "__main__":
    main()

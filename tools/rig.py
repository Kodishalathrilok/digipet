"""Cutout rig: turn one layered dog drawing into animation frames.

You draw the dog ONCE, side view, with each moving part on its own layer.
Export every layer at the SAME canvas size (do not crop them) so all parts are
already positioned relative to each other -- that rest pose is the rig's
identity, and it means the only thing you have to tell me per part is where it
pivots.

    python tools/rig.py init      # inspect parts/, guess pivots, write rig.json
                                  #   + render pivots-debug.png to check them
    python tools/rig.py build     # render every animation to assets/frames/
    python tools/rig.py preview   # write animated GIFs to art-test/

Why this rather than 3D or per-frame AI generation: every frame is literally
the same pixels, transformed. Character consistency is structural rather than
something you have to fight for, alpha is whatever you authored, and changing
the timing or adding a new animation is a config edit rather than a redraw.
"""

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(r"C:\dev\digipet")
PARTS = ROOT / "assets" / "parts"
RIG = PARTS / "rig.json"
OUT = ROOT / "digipet-app" / "assets" / "frames"
DEBUG = ROOT / "art-test"

# Parts we know how to animate. Anything else is drawn but never moves.
# Order here is only a fallback for z when the rig does not specify one.
KNOWN = [
    "tail", "leg_bl", "leg_fl", "body", "head", "ear", "leg_br", "leg_fr",
]


# ----------------------------------------------------------------- geometry

def rot(v, deg):
    """Rotate a vector by degrees, screen coords (y down, positive = clockwise)."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


class Node:
    """One part in the rig, positioned by its parent's rotation."""

    def __init__(self, name, img, pivot, parent, z):
        self.name = name
        self.img = img
        self.pivot = pivot          # in shared-canvas coords (rest pose)
        self.parent = parent
        self.z = z
        # Pad so rotation cannot clip the part against its own bounds.
        d = int(math.hypot(*img.size)) // 2 + 8
        self.pad = d
        self.padded = Image.new("RGBA", (img.width + 2 * d, img.height + 2 * d), (0, 0, 0, 0))
        self.padded.paste(img, (d, d))
        self.padded_pivot = (pivot[0] + d, pivot[1] + d)


def world(nodes, name, angles, cache):
    """(world_angle, world_pivot) for a part, resolving parents recursively."""
    if name in cache:
        return cache[name]
    n = nodes[name]
    local = angles.get(name, 0.0)
    if n.parent is None:
        res = (local, n.pivot)
    else:
        pa, ppivot = world(nodes, n.parent, angles, cache)
        # The part sits at a fixed offset from its parent in the rest pose;
        # when the parent rotates, that offset rotates with it.
        v = (n.pivot[0] - nodes[n.parent].pivot[0], n.pivot[1] - nodes[n.parent].pivot[1])
        v = rot(v, pa)
        res = (pa + local, (ppivot[0] + v[0], ppivot[1] + v[1]))
    cache[name] = res
    return res


def render(nodes, canvas, angles, offset=(0.0, 0.0)):
    """Composite one frame."""
    out = Image.new("RGBA", canvas, (0, 0, 0, 0))
    cache = {}
    for name in sorted(nodes, key=lambda k: nodes[k].z):
        n = nodes[name]
        ang, pivot = world(nodes, name, angles, cache)
        # rotate() with expand=False keeps the pivot at the same pixel, which is
        # exactly what we want -- the padding is what stops it clipping.
        img = n.padded.rotate(-ang, resample=Image.BICUBIC, center=n.padded_pivot)
        px = int(round(pivot[0] + offset[0] - n.padded_pivot[0]))
        py = int(round(pivot[1] + offset[1] - n.padded_pivot[1]))
        out.alpha_composite(img, (px, py))
    return out


# ----------------------------------------------------------------- animation

def ease(t):
    """Smoothstep, for swings that start and stop rather than snapping."""
    return t * t * (3 - 2 * t)


def leg_angle(t, phase, stance=0.62, amp=26.0):
    """Quadruped leg curve.

    A sine wave here looks like the dog is swimming. Real gait has two distinct
    halves: a long STANCE where the planted foot rotates backward at a steady
    rate, and a shorter SWING where it whips forward. Splitting them is most of
    the difference between "cutout puppet" and "reads as walking".
    """
    p = (t + phase) % 1.0
    if p < stance:
        k = p / stance                       # planted: sweep back, linear
        return amp - 2 * amp * k
    k = (p - stance) / (1.0 - stance)        # airborne: swing forward, eased
    return -amp + 2 * amp * ease(k)


def walk_angles(t, cfg):
    """Lateral-sequence walk: back-left, front-left, back-right, front-right."""
    amp = cfg.get("leg_amp", 26.0)
    st = cfg.get("stance", 0.62)
    a = {
        "leg_bl": leg_angle(t, 0.00, st, amp),
        "leg_fl": leg_angle(t, 0.25, st, amp),
        "leg_br": leg_angle(t, 0.50, st, amp),
        "leg_fr": leg_angle(t, 0.75, st, amp),
        # Tail and head lag the body a little -- secondary motion is what stops
        # a rig looking mechanical.
        "tail": 7.0 * math.sin(2 * math.pi * (t + 0.15)),
        "head": 2.5 * math.sin(2 * math.pi * (t + 0.10)),
        "ear": 6.0 * math.sin(2 * math.pi * (t + 0.30)),
        "body": 1.2 * math.sin(4 * math.pi * t),
    }
    # Body rises and falls twice per cycle, once per diagonal pair landing.
    bob = -abs(math.sin(2 * math.pi * t)) * cfg.get("bob", 3.0)
    return a, (0.0, bob)


def idle_angles(t, cfg):
    """Mostly still. Sparse micro-motion, not a constant loop.

    This is a CPU decision as much as an art one: the renderer issues no frames
    at all while nothing changes, so an always-breathing idle would forfeit a
    0% idle state. Short bursts separated by stillness read as more alive than
    a metronome anyway.
    """
    a = {
        "tail": 3.0 * math.sin(2 * math.pi * t),
        "ear": 4.0 * math.sin(4 * math.pi * t),
        "head": 1.5 * math.sin(2 * math.pi * t),
    }
    return a, (0.0, -0.8 * abs(math.sin(math.pi * t)))


def sleep_angles(t, cfg):
    """Slow breathe: a small, steady rise and fall."""
    b = math.sin(2 * math.pi * t)
    a = {"head": 1.0 * b, "ear": 1.5 * b, "tail": 1.0 * b}
    return a, (0.0, -1.5 * b)


ANIMS = {
    "walk": (walk_angles, 12),
    "idle": (idle_angles, 8),
    "sleep": (sleep_angles, 6),
}


# ----------------------------------------------------------------- commands

def load_parts():
    if not PARTS.is_dir():
        sys.exit(f"no parts directory: {PARTS}\nSee `python tools/rig.py help`.")
    imgs = {}
    for p in sorted(PARTS.glob("*.png")):
        im = Image.open(p).convert("RGBA")
        imgs[p.stem] = im
    if not imgs:
        sys.exit(f"no PNGs in {PARTS}")
    sizes = {im.size for im in imgs.values()}
    if len(sizes) != 1:
        sys.exit(
            "every part must be exported at the SAME canvas size so the rest "
            f"pose lines up. Found: {sorted(sizes)}"
        )
    return imgs, next(iter(sizes))


def guess_pivot(name, im):
    """A first guess at each joint, assuming the dog faces RIGHT.

    A joint is where the part meets its parent, so the guess is the edge
    nearest the attachment: legs hinge at the top, the tail at its body end
    (right), the head at its neck end (lower-left), an ear at its base
    (bottom). These are starting points -- check pivots-debug.png and nudge.
    """
    bbox = im.getbbox()
    if not bbox:
        return [im.width // 2, im.height // 2]
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    if name.startswith("leg"):
        return [cx, y0 + h // 8]              # hip / shoulder
    if name == "tail":
        return [x1 - w // 8, cy]              # meets the rump
    if name == "head":
        return [x0 + w // 5, y1 - h // 4]     # base of the neck
    if name == "ear":
        return [cx, y1 - h // 8]              # base of the ear
    return [cx, cy]


def cmd_init():
    imgs, canvas = load_parts()
    # split_parts.py measures joints from where the painted regions actually
    # touch, which beats any bbox heuristic -- prefer it when present.
    meta_p = PARTS / "parts_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    joints = meta.get("joints", {})
    parents = meta.get("parent", {})
    rig = {"canvas": list(canvas), "config": {"leg_amp": 26.0, "stance": 0.62, "bob": 3.0}, "parts": {}}
    for name, im in imgs.items():
        z = KNOWN.index(name) if name in KNOWN else len(KNOWN)
        parent = None
        if name == "body":
            parent = None
        elif name == "ear":
            parent = "head"
        elif name in ("head", "tail") or name.startswith("leg"):
            parent = "body"
        parent = parents.get(name, parent)
        pivot = joints.get(name) or guess_pivot(name, im)
        rig["parts"][name] = {"z": z, "parent": parent, "pivot": pivot}
    RIG.write_text(json.dumps(rig, indent=2))
    print(f"wrote {RIG}")

    # A debug image so pivots can be checked by eye rather than by guesswork.
    DEBUG.mkdir(parents=True, exist_ok=True)
    flat = Image.new("RGBA", canvas, (28, 28, 36, 255))
    for name in sorted(imgs, key=lambda k: rig["parts"][k]["z"]):
        flat.alpha_composite(imgs[name])
    d = ImageDraw.Draw(flat)
    for name, spec in rig["parts"].items():
        x, y = spec["pivot"]
        d.line([(x - 9, y), (x + 9, y)], fill=(255, 80, 80, 255), width=2)
        d.line([(x, y - 9), (x, y + 9)], fill=(255, 80, 80, 255), width=2)
        d.text((x + 11, y - 6), name, fill=(255, 220, 120, 255))
    flat.save(DEBUG / "pivots-debug.png")
    print(f"wrote {DEBUG / 'pivots-debug.png'} -- check the crosshairs, then edit rig.json")


def build_nodes(rig, imgs):
    nodes = {}
    for name, spec in rig["parts"].items():
        if name not in imgs:
            continue
        nodes[name] = Node(name, imgs[name], tuple(spec["pivot"]), spec.get("parent"), spec.get("z", 0))
    return nodes


def cmd_build(preview=False):
    imgs, canvas = load_parts()
    if not RIG.exists():
        sys.exit(f"no {RIG} -- run `python tools/rig.py init` first")
    rig = json.loads(RIG.read_text())
    nodes = build_nodes(rig, imgs)
    cfg = rig.get("config", {})

    OUT.mkdir(parents=True, exist_ok=True)
    if not preview:
        for old in OUT.glob("*.png"):
            old.unlink()

    manifest = {"canvas": list(canvas), "animations": {}}
    for anim, (fn, count) in ANIMS.items():
        frames = []
        for i in range(count):
            t = i / count
            angles, offset = fn(t, cfg)
            frames.append(render(nodes, canvas, angles, offset))

        if preview:
            DEBUG.mkdir(parents=True, exist_ok=True)
            # Flatten onto a dark background: a GIF cannot show alpha usefully.
            flat = []
            for f in frames:
                bg = Image.new("RGBA", canvas, (28, 28, 36, 255))
                bg.alpha_composite(f)
                flat.append(bg.convert("P", palette=Image.ADAPTIVE))
            ms = {"walk": 100, "idle": 140, "sleep": 220}[anim]
            flat[0].save(
                DEBUG / f"preview-{anim}.gif",
                save_all=True, append_images=flat[1:], duration=ms, loop=0, disposal=2,
            )
            print(f"  art-test/preview-{anim}.gif ({count} frames @ {ms}ms)")
            strip = Image.new("RGBA", (canvas[0] * count, canvas[1]), (28, 28, 36, 255))
            for i, f in enumerate(frames):
                strip.alpha_composite(f, (i * canvas[0], 0))
            scale = min(1.0, 1600 / strip.width)
            strip.resize((int(strip.width * scale), int(strip.height * scale)), Image.LANCZOS)                  .save(DEBUG / f"strip-{anim}.png")
        else:
            for i, f in enumerate(frames):
                f.save(OUT / f"{anim}_{i+1:02d}.png")
            manifest["animations"][anim] = count
            print(f"  {anim}: {count} frames")

    if not preview:
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"\nwrote {OUT}")


HELP = """\
Prepare your drawing like this:

  1. Draw the dog ONCE, side view, facing right.
  2. Put each moving piece on its own layer:
       body  head  ear  tail  leg_fl  leg_fr  leg_bl  leg_br
     (fl = front-left, br = back-right. Near-side legs should be a slightly
      lighter shade than far-side ones -- it reads as depth for free.)
  3. Export EVERY layer as a PNG at the SAME canvas size. Do not crop or
     trim them; each part must stay where it sits in the finished drawing.
     Photoshop/Krita/GIMP all have "export layers" for this.
  4. Put them in  assets/parts/  named exactly as above.

Then:
  python tools/rig.py init      # guess pivots, write rig.json + pivots-debug.png
  python tools/rig.py preview   # GIFs in art-test/ -- iterate here, it is fast
  python tools/rig.py build     # final PNG frames the app loads

Pivots are joints: where the leg meets the body, where the tail meets the
rump, where the head meets the neck. Nudge them in rig.json until the preview
looks right. Tune leg_amp / stance / bob in rig.json's "config" for stride
length, weight, and bounce.
"""


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "init":
        cmd_init()
    elif cmd == "build":
        cmd_build(preview=False)
    elif cmd == "preview":
        cmd_build(preview=True)
    else:
        print(HELP)


if __name__ == "__main__":
    main()

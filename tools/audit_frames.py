"""Measure where the cat actually sits in every frame of every clip.

Answers the questions that decide whether the animation is stable:

    is the cat the same size in every frame?
    do its feet stay on one line?
    does its body stay in one place horizontally?
    do the clips agree with each other at the frames where they hand over?

The cat has to be separated from the other things drawn on the canvas -- the
portal in the fetch clip, the question marks in the thinking clip -- so shapes
are found by connected component, the portal identified as the one that is
mostly dark, and small shapes (question marks) ignored.

    python tools/audit_frames.py
"""

import json
import os
import sys
from collections import deque

from PIL import Image

FRAMES = os.path.join(os.path.dirname(__file__), "..", "digipet-app", "assets", "frames")


def components(im, min_px=40):
    """Connected shapes in the alpha channel, largest first."""
    a = im.getchannel("A")
    w, h = im.size
    ap = a.load()
    seen = bytearray(w * h)
    out = []
    for sy in range(h):
        for sx in range(w):
            if seen[sy * w + sx] or ap[sx, sy] < 24:
                continue
            q = deque([(sx, sy)])
            seen[sy * w + sx] = 1
            n = 0
            x0 = x1 = sx
            y0 = y1 = sy
            dark = 0
            px = im.load()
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
            if n >= min_px:
                out.append(
                    {"n": n, "box": (x0, y0, x1 + 1, y1 + 1), "dark": dark / max(1, n)}
                )
    out.sort(key=lambda c: -c["n"])
    return out


def cat_of(im):
    """The cat: the largest shape that is not mostly dark (that is the portal)."""
    for c in components(im):
        if c["dark"] < 0.55:
            return c
    return None


def main():
    man = json.load(open(os.path.join(FRAMES, "clips.json")))
    print(f"canvas {man['canvas']}   declared anchor {man['cat_anchor']}\n")

    summary = {}
    for name in ("rest", "thinking", "sleepy", "fetch"):
        files = man["clips"][name]["frames"]
        print(f"--- {name} " + "-" * (62 - len(name)))
        print(f"{'#':>3} {'body w':>7} {'body h':>7} {'centre':>7} {'baseline':>9}  note")
        rows = []
        for i, f in enumerate(files, 1):
            im = Image.open(os.path.join(FRAMES, f)).convert("RGBA")
            c = cat_of(im)
            if not c:
                print(f"{i:3} {'-':>7} {'-':>7} {'-':>7} {'-':>9}  no cat (portal only)")
                rows.append(None)
                continue
            x0, y0, x1, y1 = c["box"]
            cx, base = (x0 + x1) // 2, y1
            rows.append((x1 - x0, y1 - y0, cx, base))
            print(f"{i:3} {x1-x0:7} {y1-y0:7} {cx:7} {base:9}")
        summary[name] = rows

        got = [r for r in rows if r]
        if len(got) > 1:
            ws = [r[0] for r in got]
            cs = [r[2] for r in got]
            bs = [r[3] for r in got]
            print(
                f"    width {min(ws)}..{max(ws)} (spread {max(ws)-min(ws)})   "
                f"centre spread {max(cs)-min(cs)}   baseline spread {max(bs)-min(bs)}"
            )
        print()

    # The frames that actually matter for a transition: where one clip hands to
    # another. Every clip is entered from rest and leaves back to it.
    print("--- handover frames " + "-" * 49)
    rest = summary["rest"][0]
    print(f"{'clip':<10} {'frame':<8} {'body w':>7} {'centre':>7} {'baseline':>9}   vs rest")
    print(f"{'rest':<10} {'only':<8} {rest[0]:7} {rest[2]:7} {rest[3]:9}   --")
    for name in ("thinking", "sleepy", "fetch"):
        rows = summary[name]
        for label, r in (("first", rows[0]), ("last", rows[-1])):
            if not r:
                continue
            dw, dc, db = r[0] - rest[0], r[2] - rest[2], r[3] - rest[3]
            # Only the baseline is flagged. Width and centre move for reasons
            # that are the animation doing its job -- a curled sleeping cat is
            # wider than a sitting one, and a cat holding a book is wider still
            # -- so flagging those was crying wolf on the artwork. A baseline
            # that disagrees with rest is the thing that reads as a jump.
            flag = "  <-- BASELINE JUMP" if abs(db) > 3 else ""
            print(
                f"{name:<10} {label:<8} {r[0]:7} {r[2]:7} {r[3]:9}   "
                f"w{dw:+d} c{dc:+d} base{db:+d}{flag}"
            )


if __name__ == "__main__":
    main()

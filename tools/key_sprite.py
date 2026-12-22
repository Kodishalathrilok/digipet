"""Key the paper background out of a hand-drawn cat and produce a sprite.

The renderer is a Win32 layered window: alpha 0 means "not there" for both
compositing and hit-testing, so the paper has to become genuinely transparent.

Colour alone cannot do it -- the cat's body is the same white as the paper, so
the only thing separating them is topology: the paper is outside the outline.
But a plain flood fill leaks, because hand-drawn linework has gaps (the fur
tufts on the cheek, the break at the chest). So the ink is dilated first to
seal those gaps, the fill runs against the sealed outline, and the resulting
background is then grown back to the true ink edge so the dilation does not eat
a halo out of the cat.
"""
import sys
from collections import deque

from PIL import Image, ImageFilter

SRC = sys.argv[1]
DST = sys.argv[2]
TARGET_H = int(sys.argv[3]) if len(sys.argv) > 3 else 270
# How wide a gap in the linework to bridge, in source pixels.
SEAL = int(sys.argv[4]) if len(sys.argv) > 4 else 4

im = Image.open(SRC).convert("RGBA")
w, h = im.size
px = im.load()
print(f"source {w}x{h}  seal radius {SEAL}")

corners = [px[0, 0], px[w - 1, 0], px[0, h - 1], px[w - 1, h - 1]]
paper = tuple(sum(c[i] for c in corners) // 4 for i in range(3))
TOL = 26
print("paper colour", paper, "tolerance", TOL)

# --- ink mask: everything that is not paper -----------------------------
ink = Image.new("L", (w, h), 0)
ip = ink.load()
n_ink = 0
for y in range(h):
    for x in range(w):
        r, g, b, _ = px[x, y]
        if (
            abs(r - paper[0]) > TOL
            or abs(g - paper[1]) > TOL
            or abs(b - paper[2]) > TOL
        ):
            ip[x, y] = 255
            n_ink += 1
print(f"ink pixels {n_ink} ({n_ink*100//(w*h)}%)")

# --- seal the gaps ------------------------------------------------------
sealed = ink.filter(ImageFilter.MaxFilter(2 * SEAL + 1))
sp = sealed.load()

# --- flood the outside, stopped by the sealed outline -------------------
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
    row = y * w
    for x in range(w):
        if seen[row + x]:
            bp[x, y] = 255

# --- grow the background back to the real ink edge ----------------------
# The seal pushed the outline outwards by SEAL, so the fill stopped that far
# short. Dilate the background the same amount, but never across real ink.
for _ in range(SEAL + 1):
    bg = bg.filter(ImageFilter.MaxFilter(3))
    bp = bg.load()
    for y in range(h):
        for x in range(w):
            if bp[x, y] and ip[x, y]:
                bp[x, y] = 0

cleared = 0
for y in range(h):
    for x in range(w):
        if bp[x, y]:
            px[x, y] = (255, 255, 255, 0)
            cleared += 1
print(f"cleared {cleared} of {w*h} px ({cleared*100//(w*h)}%) as background")

bbox = im.getbbox()
print("cat bbox", bbox)
im = im.crop(bbox)
cw, ch = im.size

scale = TARGET_H / ch
out = im.resize((max(1, round(cw * scale)), TARGET_H), Image.LANCZOS)

# Any non-zero alpha is solid to the mouse, so a soft resampled edge would make
# an invisible halo clickable. Drop the faintest pixels outright.
o = out.load()
ow, oh = out.size
for y in range(oh):
    for x in range(ow):
        r, g, b, a = o[x, y]
        if a < 24:
            o[x, y] = (r, g, b, 0)

out.save(DST, "PNG", optimize=True)
print("sprite", out.size, "->", DST)

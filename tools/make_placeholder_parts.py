"""Generate crude placeholder parts, so the rig can be tested (and so the layer
structure is unambiguous when you prepare the real drawing).

Every part is written at the SAME canvas size with the piece already in its
finished position -- that is the one thing the rig requires of your artwork.
"""

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(r"C:\dev\digipet\assets\parts")
W, H = 320, 220

BODY = (176, 122, 88, 255)
DARK = (140, 96, 68, 255)      # far-side legs: darker reads as depth
LIGHT = (196, 142, 104, 255)   # near-side legs
HEAD = (186, 132, 96, 255)


def blank():
    return Image.new("RGBA", (W, H), (0, 0, 0, 0))


def save(name, im):
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / f"{name}.png")
    print(f"  {name}.png")


def leg(x, colour):
    im = blank()
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([x - 11, 138, x + 11, 200], radius=11, fill=colour)
    return im


def main():
    print(f"writing placeholder parts to {OUT} ({W}x{H})")

    im = blank()
    ImageDraw.Draw(im).ellipse([88, 84, 232, 160], fill=BODY)
    save("body", im)

    im = blank()
    d = ImageDraw.Draw(im)
    d.ellipse([214, 54, 278, 114], fill=HEAD)      # skull
    d.ellipse([258, 78, 298, 106], fill=HEAD)      # muzzle
    d.ellipse([282, 84, 292, 94], fill=(40, 32, 28, 255))  # nose
    save("head", im)

    im = blank()
    ImageDraw.Draw(im).polygon([(222, 62), (238, 20), (250, 64)], fill=DARK)
    save("ear", im)

    im = blank()
    ImageDraw.Draw(im).rounded_rectangle([54, 92, 100, 108], radius=8, fill=BODY)
    save("tail", im)

    save("leg_bl", leg(112, DARK))
    save("leg_fl", leg(206, DARK))
    save("leg_br", leg(126, LIGHT))
    save("leg_fr", leg(220, LIGHT))

    print("\nnow: python tools/rig.py init")


if __name__ == "__main__":
    main()

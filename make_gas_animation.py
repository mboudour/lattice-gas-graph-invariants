"""A gas fills a void in a closed box, for two lattice gases side by side.

Left:  HPP, square lattice, only head-on pairs scatter.
Right: FHP, triangular lattice, head-on pairs and symmetric triples scatter.
Brightness is particle density, averaged over 6 x 6 lattice units per pixel.

Usage:  python make_gas_animation.py [output.gif]
Needs:  a C compiler (cc), numpy, cairocffi, ffmpeg. gas_void.c must be alongside.
"""
import pathlib
import subprocess
import sys
import tempfile

import cairocffi as cairo
import numpy as np

SIDE, PIX = 1800, 300                  # box side: lattice units, pixels
FRAMES, STEPS, FPS = 120, 16, 12.5
DENSITY, WHITE, LEVELS = 0.30, 0.42, 9 # occupation at start, at white; grey levels
GAP, TOP, BOTTOM = 24, 66, 40
W, H = 2 * PIX + 3 * GAP, TOP + PIX + BOTTOM
XS = (GAP, 2 * GAP + PIX)


def simulate(model, folder):
    exe = pathlib.Path(folder) / "gas_void"
    if not exe.exists():
        src = pathlib.Path(__file__).resolve().parent / "gas_void.c"
        subprocess.run(["cc", "-O3", "-march=native", "-o", exe, src, "-lm"], check=True)
    args = [exe, model, SIDE, PIX, FRAMES, STEPS, DENSITY, 1]
    raw = subprocess.run([str(a) for a in args], check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, np.uint8).reshape(FRAMES, PIX, PIX)


def text(c, x, y, s, size, grey=1.0, align="l"):
    c.select_font_face("DejaVu Sans")
    c.set_font_size(size)
    w = c.text_extents(s)[4]
    c.set_source_rgb(grey, grey, grey)
    c.move_to(x - {"l": 0, "c": w / 2, "r": w}[align], y)
    c.show_text(s)


def main(out):
    with tempfile.TemporaryDirectory() as tmp:
        gas = [simulate(4, tmp), simulate(6, tmp)]
    lut = np.clip(np.arange(256) / 255 / WHITE, 0, 1)
    lut = (np.round(lut * (LEVELS - 1)) / (LEVELS - 1) * 255).astype(np.uint8)

    base = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(base)
    c.paint()
    for x, a, b in ((XS[0], "Square lattice (HPP)", "Only pairs of particles scatter"),
                    (XS[1], "Triangular lattice (FHP)", "Pairs and triples scatter")):
        text(c, x, 28, a, 19)
        text(c, x, 51, b, 15, 0.75)
        c.rectangle(x - 1, TOP - 1, PIX + 2, PIX + 2)
        c.set_source_rgb(0.85, 0.8, 0.1)
        c.set_line_width(2)
        c.stroke()
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr0",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-filter_complex",
         "split[a][b];[a]palettegen=max_colors=24[p];[b][p]paletteuse=dither=none",
         "-loop", "0", out], stdin=subprocess.PIPE)
    for f in range(FRAMES):
        surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        c = cairo.Context(surf)
        c.set_source_surface(base)
        c.paint()
        text(c, W / 2, H - 13, f"Time step {f * STEPS}", 16, 0.9, "c")
        surf.flush()
        a = np.frombuffer(surf.get_data(), np.uint8).reshape(H, W, 4).copy()
        for x, g in zip(XS, gas):
            a[TOP:TOP + PIX, x:x + PIX, :3] = lut[g[f]][..., None]
        enc.stdin.write(a.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    return gas


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gas_void.gif")

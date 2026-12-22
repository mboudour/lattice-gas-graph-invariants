"""Lattice gas on a 4-regular graph: every straight-ahead line keeps its momentum.

Five overlapping circles form a planar 4-regular graph. Nodes are the crossing
points and each circle is one closed straight-ahead line. Particles advance one
edge per step. Two particles meeting head-on at a node leave head-on along the
other circle; in every other case particles go straight.

The dynamics is reversible and deterministic, so orbits are periodic. The script
searches for an orbit of convenient period and draws it as a looping GIF.

Usage:  python make_animation.py [output.gif]
Needs:  numpy, cairocffi, ffmpeg
"""
import math
import subprocess
import sys

import cairocffi as cairo
import numpy as np

L = 5
NAMES = "ABCDE"
COLORS = ["#0072B2", "#D55E00", "#00785A", "#A8437F", "#8A6100"]
INK, GREY, PALE = "#222222", "#6B6B6B", "#DDDDDD"
W, H = 1000, 580
FPS, SUB = 25, 12                      # frames per second, frames per step
CX, CY, EXTENT = 265, 325, 222         # centre and half-size of the drawing


# ---------------------------------------------------------------- the graph
def arrangement(ratio):
    """Circles of radius ratio, centres on the unit pentagon."""
    ang = [-math.pi / 2 + 2 * math.pi * k / L for k in range(L)]
    cen = np.array([(math.cos(a), math.sin(a)) for a in ang])
    pts, owners = [], []
    for i in range(L):
        for j in range(i + 1, L):
            d = cen[j] - cen[i]
            dist = np.hypot(*d)
            h = math.sqrt(ratio ** 2 - dist ** 2 / 4)
            mid, nrm = (cen[i] + cen[j]) / 2, np.array([-d[1], d[0]]) / dist
            for s in (1, -1):
                pts.append(mid + s * h * nrm)
                owners.append((i, j))
    return cen, np.array(pts), owners


def separation(ratio):
    _, p, _ = arrangement(ratio)
    d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
    return d[np.triu_indices(len(p), 1)].min() / (1 + ratio)


RATIO = max(np.linspace(1.03, 3.0, 400), key=separation)
cen, pts, owners = arrangement(RATIO)
scale = EXTENT / (1 + RATIO)
cen, pts, R = cen * scale, pts * scale, RATIO * scale
n = len(pts)

# seq[l]: nodes met along circle l; theta[l]: their angles
seq, theta = [], []
for l in range(L):
    on = [v for v in range(n) if l in owners[v]]
    a = {v: math.atan2(pts[v][1] - cen[l][1], pts[v][0] - cen[l][0]) % (2 * math.pi) for v in on}
    on.sort(key=a.get)
    seq.append(on)
    theta.append([a[v] for v in on])
K = len(seq[0])                        # nodes per line
place = {(l, v): i for l in range(L) for i, v in enumerate(seq[l])}

# State s[l, i, o]: a particle is arriving at the i-th node of line l,
# moving with increasing (o=0) or decreasing (o=1) angle.


def collide(s):
    out, hits = s.copy(), []
    for v, (a, b) in enumerate(owners):
        i, j = place[a, v], place[b, v]
        A, B = s[a, i].sum(), s[b, j].sum()
        if (A, B) in ((2, 0), (0, 2)):
            out[a, i], out[b, j] = s[b, j], s[a, i]
            hits.append(v)
    return out, hits


def step(s):
    """Collide at the nodes, then move one edge on."""
    m, hits = collide(s)
    new = np.empty_like(m)
    new[:, :, 0] = np.roll(m[:, :, 0], 1, axis=1)
    new[:, :, 1] = np.roll(m[:, :, 1], -1, axis=1)
    return new, m, hits


def momentum(s):
    return s[:, :, 0].sum(1).astype(int) - s[:, :, 1].sum(1)


# ---------------------------------------------------------------- the orbit
def find_orbit(lo=24, hi=40, tries=60000, seed=0):
    rng = np.random.default_rng(seed)
    best, best_score = None, -1
    for _ in range(tries):
        s0 = (rng.random((L, K, 2)) < rng.uniform(0.12, 0.24)).astype(np.int8)
        if len(set(momentum(s0))) < L:
            continue
        s, hits = s0, 0
        for t in range(1, hi + 1):
            s, _, h = step(s)
            hits += len(h)
            if (s == s0).all():
                break
        else:
            continue
        if t >= lo and hits / t > best_score:
            best, best_score = (s0, t, hits), hits / t
    return best


# ---------------------------------------------------------------- drawing
def rgb(h):
    return tuple(int(h[k:k + 2], 16) / 255 for k in (1, 3, 5))


def text(c, x, y, s, size, color=INK, bold=False, align="l"):
    c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL,
                       cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(size)
    w = c.text_extents(s)[4]
    c.set_source_rgb(*rgb(color))
    c.move_to(x - {"l": 0, "c": w / 2, "r": w}[align], y)
    c.show_text(s)


PX, PW = 595, 325                      # plot panels: left edge, width
P1, P2, PH = 145, 370, 150             # top edges, height


def static_layer(T, mom, cnt):
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(surf)
    c.set_source_rgb(1, 1, 1)
    c.paint()
    text(c, 24, 40, "Particles scatter, yet every line keeps its momentum", 25)
    text(c, 24, 68, "Lattice gas on a 4-regular graph. Each circle is one straight-ahead line.", 16, GREY)
    for l in range(L):
        c.new_path()
        c.arc(CX + cen[l][0], CY + cen[l][1], R, 0, 2 * math.pi)
        c.set_source_rgba(*rgb(COLORS[l]), 0.45)
        c.set_line_width(2.5)
        c.stroke()
        u = cen[l] / np.hypot(*cen[l])
        p = cen[l] + u * (R + 15)
        text(c, CX + p[0], CY + p[1] + 6, NAMES[l], 18, COLORS[l], True, "c")
    for p in pts:
        c.new_path()
        c.arc(CX + p[0], CY + p[1], 3.5, 0, 2 * math.pi)
        c.set_source_rgb(*rgb(GREY))
        c.fill()
    lim = []
    for top, title, data in ((P1, "Momentum of each line (constant)", mom),
                             (P2, "Particles on each line (changing)", cnt)):
        lo, hi = int(data.min()), int(data.max())
        lim.append((lo - 0.5, hi + 0.5))
        text(c, PX - 34, top - 16, title, 17)
        c.set_source_rgb(*rgb(GREY))
        c.set_line_width(1.2)
        c.move_to(PX, top)
        c.line_to(PX, top + PH)
        c.line_to(PX + PW, top + PH)
        c.stroke()
        stride = 1 if hi - lo <= 6 else 2
        for v in range(lo, hi + 1, stride):
            y = ypix(v, top, lim[-1])
            c.move_to(PX - 5, y)
            c.line_to(PX, y)
            c.set_source_rgb(*rgb(GREY))
            c.stroke()
            text(c, PX - 10, y + 5, str(v).replace("-", "\u2212"), 15, GREY, align="r")
    for t in range(0, T + 1, 8):
        x = PX + PW * t / T
        for top in (P1, P2):
            c.move_to(x, top + PH)
            c.line_to(x, top + PH + 5)
            c.set_source_rgb(*rgb(GREY))
            c.stroke()
        text(c, x, P2 + PH + 21, str(t), 15, GREY, align="c")
    text(c, PX + PW / 2, P2 + PH + 42, "Time step", 16, INK, align="c")
    return surf, lim


def ypix(v, top, lim):
    return top + PH * (1 - (v - lim[0]) / (lim[1] - lim[0]))


def particle(c, l, i, o, f):
    """Particle that left the i-th node of line l, a fraction f along its edge."""
    j = (i + 1) % K if o == 0 else (i - 1) % K
    d = (theta[l][j] - theta[l][i]) % (2 * math.pi)
    if o:
        d -= 2 * math.pi
    a = theta[l][i] + f * d
    x, y = CX + cen[l][0] + R * math.cos(a), CY + cen[l][1] + R * math.sin(a)
    c.save()
    c.translate(x, y)
    c.rotate(a + (math.pi / 2 if o == 0 else -math.pi / 2))
    c.move_to(11, 0)
    c.line_to(-8, 7.5)
    c.line_to(-4, 0)
    c.line_to(-8, -7.5)
    c.close_path()
    c.restore()
    c.set_source_rgb(1, 1, 1)
    c.set_line_width(3)
    c.stroke_preserve()
    c.set_source_rgb(*rgb(COLORS[l]))
    c.fill()


def main(out):
    s0, T, nhits = find_orbit()
    states, moved, hits, s = [], [], [], s0
    for _ in range(T):
        new, m, h = step(s)
        states.append(s)
        moved.append(m)
        hits.append(h)
        s = new
    assert (s == s0).all()
    mom = np.array([momentum(m) for m in moved])
    cnt = np.array([m.sum((1, 2)) for m in moved])
    assert (mom == mom[0]).all() and (cnt.sum(1) == cnt[0].sum()).all()
    print(f"nodes {n}, lines {L}, particles {cnt[0].sum()}, period {T}, head-on collisions {nhits}")
    print("momenta", dict(zip(NAMES, mom[0].tolist())), "| particles per line, min to max",
          {a: (int(cnt[:, k].min()), int(cnt[:, k].max())) for k, a in enumerate(NAMES)})

    base, lim = static_layer(T, mom, cnt)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr0",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-filter_complex",
         "split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];"
         "[b][p]paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", out],
        stdin=subprocess.PIPE)
    # Lines with equal counts are drawn side by side, a few pixels apart
    off = [(k - (L - 1) / 2) * 3.2 for k in range(L)]
    for fr in range(T * SUB):
        t, f = divmod(fr, SUB)
        f /= SUB
        surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        c = cairo.Context(surf)
        c.set_source_surface(base)
        c.paint()
        for v in hits[t]:              # flash where a head-on collision happened
            if f < 0.75:
                c.new_path()
                c.arc(CX + pts[v][0], CY + pts[v][1], 9 + 16 * f, 0, 2 * math.pi)
                c.set_source_rgba(*rgb(INK), 0.9 * (1 - f / 0.75))
                c.set_line_width(2.5)
                c.stroke()
        for l, i, o in np.argwhere(moved[t]):
            particle(c, l, i, o, f)
        x_now = PX + PW * (t + f) / T
        for top, data, lm, shift in ((P1, mom, lim[0], False), (P2, cnt, lim[1], True)):
            for l in range(L):
                d = off[l] if shift else 0
                c.move_to(PX, ypix(data[0, l], top, lm) + d)
                for q in range(t + 1):
                    y = ypix(data[q, l], top, lm) + d
                    c.line_to(PX + PW * q / T, y)
                    c.line_to(min(PX + PW * (q + 1) / T, x_now), y)
                c.set_source_rgb(*rgb(COLORS[l]))
                c.set_line_width(2.6)
                c.stroke()
                if not shift:
                    text(c, PX + PW + 10, ypix(data[0, l], top, lm) + 6, NAMES[l], 17, COLORS[l], True)
        # labels of the lower panel follow the curves; equal counts share a row
        rows = {}
        for l in range(L):
            rows.setdefault(int(cnt[t, l]), []).append(l)
        for v, ls in rows.items():
            for k, l in enumerate(ls):
                text(c, x_now + 8 + 14 * k, ypix(v, P2, lim[1]) + 6, NAMES[l], 15, COLORS[l], True)
        surf.flush()
        enc.stdin.write(bytes(surf.get_data()))
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "line_momentum.gif")

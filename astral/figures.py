"""Figures: the cast and set pieces of ASTRAL AGE, all drawn from vector geometry.

  (Oriel the Wayfarer lives in wayfarer.py.)
  The Glass Oracle    - a floating faceted chrome mask with cyan eye-slits and a third-eye sigil.
  The Star Serpent    - a coiling serpent of crystal scales with horned head.
  The Crystal King    - a colossal crowned silhouette with crystal spires, pauldrons and burning eyes.
  Crystals, chrome pyramid - set dressing.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from .core import H, SS, W, Pen, add, blur, coords, col, over
from .cosmos import chrome_env
from .sigils import Sigil


# ---------------------------------------------------------------- facet canvas
class Facets:
    """RGBA painter's-order polygon canvas (supersampled) for flat-shaded geometry."""

    def __init__(self, ss=SS):
        self.ss = ss
        self.im = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im, "RGBA")

    def poly(self, pts, rgb, a=1.0, outline=None, ow=1.0):
        c = tuple(int(np.clip(v, 0, 1) * 255) for v in rgb) + (int(np.clip(a, 0, 1) * 255),)
        p = [(x * self.ss, y * self.ss) for x, y in pts]
        self.d.polygon(p, fill=c)
        if outline is not None:
            oc = tuple(int(np.clip(v, 0, 1) * 255) for v in outline) + (255,)
            self.d.line(p + [p[0]], fill=oc, width=max(1, int(ow * self.ss)), joint="curve")

    def composite(self, img, gain=1.0):
        small = np.asarray(self.im.resize((W, H), Image.BOX), np.float32) / 255.0
        a = small[..., 3:4]
        rgb = small[..., :3] * gain
        img *= (1 - a)
        img += rgb * a
        return a[..., 0]


def rot(pts, cx, cy, ang):
    c, s = math.cos(ang), math.sin(ang)
    return [(cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c) for x, y in pts]

# ---------------------------------------------------------------- the Glass Oracle
_RH = {
    "F0": (0, -0.68, 0.05), "F1": (0.32, -0.6, -0.05), "F2": (0.48, -0.3, -0.25), "F3": (0.5, 0.05, -0.3),
    "F4": (0.4, 0.38, -0.25), "F5": (0.2, 0.6, -0.08), "F6": (0, 0.68, 0.0),
    "B0": (0, -0.25, 0.14), "B1": (0.22, -0.2, 0.1), "B2": (0.4, -0.12, -0.05),
    "N0": (0, 0.14, 0.28), "N1": (0.09, 0.2, 0.14), "C": (0.28, 0.16, 0.02),
    "M0": (0, 0.38, 0.12), "M1": (0.15, 0.39, 0.02),
}
_TRIS = [("F0", "F1", "B1"), ("F0", "B1", "B0"), ("F1", "F2", "B2"), ("F1", "B2", "B1"), ("F2", "F3", "B2"),
         ("B2", "F3", "C"), ("B1", "B2", "C"), ("B0", "B1", "N0"), ("B1", "C", "N1"), ("B1", "N1", "N0"),
         ("F3", "F4", "C"), ("C", "F4", "M1"), ("C", "M1", "N1"), ("N1", "M1", "M0"), ("N1", "M0", "N0"),
         ("F4", "F5", "M1"), ("M1", "F5", "M0"), ("F5", "F6", "M0")]


def oracle(img, cx, cy, w, t, yaw=0.0, eye=(0.3, 1.0, 1.0), lights=((1.0, 0.3, 0.8), (0.3, 0.8, 1.0))):
    """Faceted chrome mask. w = face width in pixels."""
    verts = {}
    for k, (x, y, z) in _RH.items():
        verts[k] = (x, y, z)
        if x != 0:
            verts[k + "'"] = (-x, y, z)
    tris = list(_TRIS) + [tuple(v + "'" if _RH[v][0] != 0 else v for v in tri)[::-1] for tri in _TRIS]
    cyw, syw = math.cos(yaw), math.sin(yaw)

    def proj(v):
        x, y, z = verts[v]
        x, z = x * cyw + z * syw, -x * syw + z * cyw
        return (cx + x * w, cy + y * w), (x, y, z)

    # crown of crystal spires fanning out behind the brow
    crown = Facets()
    for k in range(-4, 5):
        a = k * 0.22 + 0.08 * math.sin(t * 0.8 + k)
        L = w * (0.62 - 0.07 * abs(k))
        bx, by = cx + math.sin(a) * w * 0.3, cy - w * 0.42 + abs(k) * w * 0.035
        hue = [(0.4, 0.95, 1.0), (0.85, 0.5, 1.0), (1.0, 0.5, 0.8)][k % 3]
        crystal(crown, bx, by, a, L, w * 0.085, hue, alpha=0.95)
    ca = crown.composite(img, gain=1.1)
    add(img, (0.5, 0.6, 1.0), blur(ca, w * 0.03) * 0.6 + blur(ca, w * 0.1) * 0.35)
    f = Facets()
    order = []
    for tri in tris:
        P = [proj(v) for v in tri]
        a, b, c = (np.array(p[1]) for p in P)
        n = np.cross(b - a, c - a)
        n = n / (np.linalg.norm(n) + 1e-9)
        if n[2] < 0:
            n = -n
        zc = (a[2] + b[2] + c[2]) / 3
        order.append((zc, P, n))
    order.sort(key=lambda o: o[0])
    for zc, P, n in order:
        ry = 2 * n[2] * (-n[1]) * 0.9 + 0.1
        base = chrome_env(np.array([ry], np.float32))[0]
        l1 = max(0.0, -n[0] * 0.8 + n[2] * 0.2)
        l2 = max(0.0, n[0] * 0.8 + n[2] * 0.2)
        c = base * 0.75 + np.array(lights[0]) * l1 * 0.35 + np.array(lights[1]) * l2 * 0.35
        f.poly([p[0] for p in P], c, 1.0, outline=(0.9, 0.85, 1.0), ow=0.8)
    a = f.composite(img)
    # eye slits
    ep = Pen()
    for sgn in (-1, 1):
        ex, ey = cx + sgn * 0.22 * w * cyw + 0.12 * w * syw, cy - 0.06 * w
        ep.poly([(ex - 0.11 * w, ey + 0.01 * w), (ex, ey - 0.03 * w), (ex + 0.11 * w, ey), (ex, ey + 0.03 * w)])
    em = ep.mask()
    flick = 0.85 + 0.15 * math.sin(t * 7.0)
    over(img, (0.02, 0.05, 0.1), em)
    add(img, eye, (em * 1.8 + blur(em, 6) * 2.0 + blur(em, 24) * 1.2) * flick)
    # third eye sigil on the brow
    sg = Sigil(9, points=9, step=4, runes=18)
    sp = Pen()
    sg.draw(sp, cx + 0.12 * w * syw, cy - 0.45 * w, w * 0.11, rot=-t * 0.6, width=max(1.0, w * 0.004))
    sm = sp.mask()
    add(img, (1.0, 0.4, 0.9), sm * 1.5 + blur(sm, 5) * 1.5)
    return a


# ---------------------------------------------------------------- the Star Serpent
def serpent(img, path, t, width=34.0, head_scale=1.0, colors=((0.3, 0.95, 1.0), (0.7, 0.4, 1.0), (1.0, 0.4, 0.8)),
            head=True, span=(0.0, 1.0), dim=1.0):
    """path: list of (x, y) from tail to head. Crystal scales + glowing spine.
    A long body can be drawn as several depth-sorted runs: span = this run's place along the whole
    body (for the taper), head = whether this run ends in the head, dim = shade for runs behind."""
    pts = np.asarray(path, np.float32)
    n = len(pts)
    if n < 3:
        return None

    def taper(i):
        k = span[0] + (span[1] - span[0]) * (i + 1) / n
        return width * (0.15 + 0.85 * math.sin(min(1.0, k * 1.15) * math.pi / 2))
    f = Facets()
    spine = Pen()
    # dark body underlay so the plates read as one creature
    body = Pen()
    for i in range(0, n - 1, 2):
        wdt = taper(i)
        body.line([tuple(pts[i]), tuple(pts[min(i + 2, n - 1)])], wdt * 1.5)
    over(img, (0.04, 0.03, 0.14), np.clip(body.mask() * 1.2, 0, 1))
    # dorsal crest: crystal fins along the back
    crest = Facets()
    for i in range(4, n - 4, 4):
        d = pts[i + 1] - pts[i - 1]
        L = float(np.hypot(*d)) + 1e-6
        nx, ny = -d[1] / L, d[0] / L
        wdt = taper(i)
        ang = math.atan2(ny, nx) + math.pi / 2
        crystal(crest, pts[i][0] + nx * wdt * 0.5, pts[i][1] + ny * wdt * 0.5, ang + 0.5,
                wdt * 1.3, wdt * 0.38, colors[(i // 4) % len(colors)], alpha=0.9)
    cm = crest.composite(img, gain=1.15 * dim)
    add(img, (0.5, 0.7, 1.0), blur(cm, 5) * 0.5)
    for i in range(n - 1):
        p0, p1 = pts[i], pts[i + 1]
        d = p1 - p0
        L = float(np.hypot(*d)) + 1e-6
        nx, ny = -d[1] / L, d[0] / L
        wdt = taper(i) * 0.8
        mid = (p0 + p1) / 2
        p0 = p0 - d * 0.6
        p1 = p1 + d * 0.6
        cl = np.array(colors[(i // 2) % len(colors)], np.float32)
        shade = 0.55 + 0.45 * math.sin(i * 0.9 + t * 4.0)
        a = (p0[0], p0[1]); b = (mid[0] + nx * wdt, mid[1] + ny * wdt)
        c = (p1[0], p1[1]); e = (mid[0] - nx * wdt, mid[1] - ny * wdt)
        edge = np.minimum(cl * 1.35 + 0.15, 1.0)
        f.poly([a, b, c, (mid[0], mid[1])], cl * shade, 0.95, outline=edge, ow=0.7)
        f.poly([a, (mid[0], mid[1]), c, e], cl * shade * 0.5, 0.95, outline=edge * 0.7, ow=0.6)
    spine.line([tuple(p) for p in pts], max(1.0, width * 0.08))
    if not head:
        a = f.composite(img, gain=1.25 * dim)
        add(img, colors[0], (blur(a, width * 0.35) * 0.5 + blur(a, width * 1.2) * 0.3) * dim)
        sm = spine.mask()
        add(img, (0.9, 1.0, 1.0), (sm * 1.2 + blur(sm, 4) * 1.5) * dim)
        return a
    # head: horned crystal
    hx, hy = pts[-1]
    d = pts[-1] - pts[-3]
    ang = math.atan2(d[1], d[0])
    hs = width * 1.7 * head_scale
    head = [(hx + hs * 1.4, hy), (hx + hs * 0.3, hy - hs * 0.55), (hx - hs * 0.4, hy - hs * 0.35),
            (hx - hs * 0.4, hy + hs * 0.35), (hx + hs * 0.3, hy + hs * 0.55)]
    head = rot(head, hx, hy, ang)
    horn1 = rot([(hx - hs * 0.2, hy - hs * 0.4), (hx - hs * 1.3, hy - hs * 1.25), (hx + hs * 0.2, hy - hs * 0.5)], hx, hy, ang)
    horn2 = rot([(hx - hs * 0.2, hy + hs * 0.4), (hx - hs * 1.3, hy + hs * 1.25), (hx + hs * 0.2, hy + hs * 0.5)], hx, hy, ang)
    f.poly(horn1, (0.85, 0.75, 1.0), 0.95, outline=(1, 1, 1), ow=0.8)
    f.poly(horn2, (0.6, 0.5, 1.0), 0.95, outline=(1, 1, 1), ow=0.8)
    f.poly(head, (0.35, 0.85, 1.0), 0.97, outline=(1, 1, 1), ow=1.0)
    f.poly([head[0], head[1], (hx, hy)], (0.8, 1.0, 1.0), 0.97)
    f.poly([head[0], head[4], (hx, hy)], (0.25, 0.5, 0.95), 0.97)
    a = f.composite(img, gain=1.25)
    add(img, colors[0], blur(a, width * 0.35) * 0.5 + blur(a, width * 1.2) * 0.3)
    sm = spine.mask()
    add(img, (0.9, 1.0, 1.0), sm * 1.2 + blur(sm, 4) * 1.5)
    # eye
    ex, ey = rot([(hx + hs * 0.45, hy - hs * 0.15)], hx, hy, ang)[0]
    eyep = Pen()
    eyep.ellipse(ex, ey, hs * 0.12, hs * 0.08)
    em = eyep.mask()
    add(img, (1.0, 0.85, 0.3), em * 2.5 + blur(em, 6) * 2.5 + blur(em, 20) * 1.2)
    return a


# ---------------------------------------------------------------- crystals
def crystal(f: Facets, bx, by, ang, length, width, hue, alpha=0.82):
    """Hexagonal prism crystal with a pointed tip, rooted at (bx, by), leaning by ang."""
    pal = np.asarray(hue, np.float32)
    L, Wd = length, width
    body_top = L * 0.78
    lx = [-Wd / 2, -Wd / 6, Wd / 6, Wd / 2]
    shades = [0.55, 1.0, 0.75]
    for k in range(3):
        quad = [(bx + lx[k], by), (bx + lx[k + 1], by), (bx + lx[k + 1], by - body_top), (bx + lx[k], by - body_top)]
        f.poly(rot(quad, bx, by, ang), pal * shades[k], alpha, outline=np.minimum(pal * 1.6, 1), ow=0.9)
    tip = (bx, by - L)
    for k in range(3):
        tri = [(bx + lx[k], by - body_top), (bx + lx[k + 1], by - body_top), tip]
        f.poly(rot(tri, bx, by, ang), np.minimum(pal * (shades[k] + 0.35), 1), alpha, outline=(1, 1, 1), ow=0.9)


# ---------------------------------------------------------------- chrome pyramid
def pyramid(img, apex, base_l, base_r, base_c, light_side=-1):
    """Two visible faces: (apex, base_l, base_c) and (apex, base_c, base_r)."""
    _, yy = coords()
    xx, _ = coords()
    h = base_c[1] - apex[1]
    for face, side in (((apex, base_l, base_c), -1), ((apex, base_c, base_r), 1)):
        pen = Pen()
        pen.poly(face)
        m = pen.mask()
        v = (yy - apex[1]) / h
        if side == light_side:
            c = chrome_env(0.95 - 1.35 * v)
        else:
            c = chrome_env(0.55 - 1.1 * v) * 0.6 + col((0.12, 0.02, 0.2)) * 0.4
        # subtle horizontal chrome bands: soft, low-gain highlights so they shimmer without striping
        band = np.sin((yy - apex[1]) * 0.12 + xx * 0.01)
        stripes = np.clip((band - 0.82) / 0.18, 0.0, 1.0).astype(np.float32) * 0.12 * (1.0 if side == light_side else 0.5)
        over(img, c + stripes[..., None], m)
    edge = Pen()
    edge.line([base_l, apex, base_r], 2.0)
    edge.line([apex, base_c], 2.6)
    em = edge.mask()
    add(img, (1.0, 0.85, 1.0), em * 1.2 + blur(em, 5) * 1.0)


# ---------------------------------------------------------------- the Crystal King (next-episode villain)
def crystal_king(img, cx, cy, s, t, rim=(1.0, 0.72, 0.35), eyes=(1.0, 0.35, 0.85)):
    """A colossal crowned silhouette rising behind the horizon: dark mass, dawn rim light,
    a seven-spire crystal crown, crystal pauldrons, a heart crystal and burning eye slits.
    (cx, cy) is the centre of the helm; s is the helm's half-width."""
    def P(u, v):
        return (cx + u * s, cy + v * s)

    body = Pen()
    body.poly([P(u, v) for u, v in ((-3.2, 4.5), (-2.7, 1.9), (-1.6, 1.05), (-0.5, 0.78), (0.5, 0.78),
                                    (1.6, 1.05), (2.7, 1.9), (3.2, 4.5))])
    body.poly([P(u, v) for u, v in ((-0.5, -0.55), (0.0, -0.8), (0.5, -0.55), (0.58, 0.18), (0.32, 0.62),
                                    (0.0, 0.76), (-0.32, 0.62), (-0.58, 0.18))])
    m = body.mask()
    over(img, (0.035, 0.0, 0.07), m)
    # dawn rim: the inner edge of the silhouette catches the light behind it
    edge = np.clip(m - blur(m, max(2.0, s * 0.05)), 0, 1) * 2.2
    add(img, rim, edge + blur(edge, 6) * 0.6)
    # faint faceting on the chest so the mass reads as crystal armour, not a hole
    chest = Facets()
    for k, (u0, u1, v0, v1) in enumerate(((-2.0, -0.5, 1.25, 2.9), (0.5, 2.0, 1.25, 2.9), (-0.9, -0.1, 0.95, 1.7),
                                          (0.1, 0.9, 0.95, 1.7))):
        chest.poly([P(u0, v0), P(u1, v0 + 0.2), P((u0 + u1) / 2, v1)], (0.09, 0.03, 0.15), 0.6,
                   outline=(0.32, 0.16, 0.42), ow=0.7)
    chest.composite(img)
    # crown: seven spires fanning from the brow, the tallest in the middle
    f = Facets()
    hues = [(0.4, 0.95, 1.0), (0.85, 0.5, 1.0), (1.0, 0.5, 0.8)]
    for k in range(7):
        q = (k - 3) / 3
        L = s * (2.2 - 1.2 * abs(q)) * (1.0 + 0.03 * math.sin(t * 2 + k))
        bx, by = P(q * 0.45, -0.55 - 0.12 * (1 - abs(q)))
        crystal(f, bx, by, q * 0.55, L, s * 0.26, hues[k % 3], alpha=0.95)
    # pauldrons: crystal clusters bursting from the shoulders
    for side in (-1, 1):
        for j, (du, dv, a, L) in enumerate(((1.55, 1.15, 1.0, 1.5), (1.15, 0.95, 0.6, 1.0), (2.1, 1.45, 1.25, 1.1))):
            bx, by = P(side * du, dv)
            crystal(f, bx, by, side * a, s * L, s * 0.28, hues[(j + (side > 0)) % 3], alpha=0.92)
    # heart crystal
    hx, hy = P(0.0, 2.15)
    crystal(f, hx, hy + s * 0.45, 0.0, s * 0.9, s * 0.42, (1.0, 0.4, 0.8), alpha=0.95)
    a = f.composite(img, gain=1.15)
    add(img, (0.7, 0.55, 1.0), blur(a, s * 0.12) * 0.7)
    # eye slits, angled down toward the centre, with a slow burning flicker
    eye = Pen()
    for side in (-1, 1):
        ex = side * 0.26
        eye.poly([P(ex - 0.17 * side, -0.02), P(ex + 0.17 * side, 0.08), P(ex + 0.15 * side, 0.15),
                  P(ex - 0.15 * side, 0.07)])
    em = eye.mask()
    burn = 1.0 + 0.25 * math.sin(t * 5.0) * math.sin(t * 1.7)
    add(img, (1.2, 1.1, 1.2), em * 1.4 * burn)
    add(img, eyes, (blur(em, 4) * 1.6 + blur(em, 18) * 1.0) * burn)
    return img

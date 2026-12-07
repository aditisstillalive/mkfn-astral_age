"""Oriel the Wayfarer: the series' hooded traveller, built from layered vector shapes.

Design (read at thumbnail size): a tall hood whose tip leans forward, a smooth chrome
visor-mask with a cyan sight-slit and a brow star, a violet scalloped mantle edged in gold,
an indigo star-chart cloak over a teal inner robe, a gold sash, and a chrome staff whose
crescent cradle holds a prism crystal. Back view swaps the face for a sigil on the mantle.
Anchor = feet centre (x, y); s = height in pixels (hood tip to hem).
"""
from __future__ import annotations

import math

import numpy as np

from .core import Pen, add, blur, coords, col, over
from .cosmos import chrome_env
from .figures import Facets, rot
from .sigils import Sigil

CLOAK = (0.07, 0.04, 0.19)
ROBE = (0.02, 0.13, 0.17)
MANTLE = (0.30, 0.05, 0.34)
GOLD = (1.0, 0.74, 0.3)
STAR_DOTS = [(-0.2, 0.1), (-0.14, 0.22), (-0.24, 0.3), (-0.17, 0.38), (0.19, 0.08), (0.23, 0.2),
             (0.17, 0.3), (0.27, 0.36), (-0.29, 0.05), (0.3, 0.12)]
STAR_LINKS = [(0, 1), (1, 2), (1, 3), (4, 5), (5, 6), (6, 7), (0, 8), (4, 9)]
BACK_SIGIL = Sigil(77, points=7, step=3, runes=14)


def smooth(pts, it=2, keep=()):
    """Chaikin corner-cutting on a closed outline; indices in `keep` stay sharp (the hood tip)."""
    pts = [(p, i in keep) for i, p in enumerate(pts)]
    for _ in range(it):
        out = []
        n = len(pts)
        for i in range(n):
            (p, sharp), (q, _) = pts[i], pts[(i + 1) % n]
            if sharp:
                out.append((p, True))
            else:
                out.append(((0.75 * p[0] + 0.25 * q[0], 0.75 * p[1] + 0.25 * q[1]), False))
            out.append(((0.25 * p[0] + 0.75 * q[0], 0.25 * p[1] + 0.75 * q[1]), False))
        pts = out
    return [p for p, _ in pts]


class Oriel:
    def __init__(self, x, y, s, facing="front", rim=(1.0, 0.3, 0.8), rim2=(0.3, 0.8, 1.0), hand=(0.41, 0.5)):
        self.x, self.y, self.s = x, y, s
        self.hand_pos = hand
        self.facing = facing
        self.rim, self.rim2 = rim, rim2

    SLIM = 0.86   # horizontal scale: a tall, narrow silhouette reads as a traveller, not a tent

    def P(self, u, v):
        return (self.x + u * self.s * self.SLIM, self.y - v * self.s)

    def Ps(self, pts):
        return [self.P(u, v) for u, v in pts]

    # -------------------------------------------------- geometry
    def hem(self, t):
        sw = 0.03 * math.sin(t * 1.7)
        pts = []
        for i in range(11):
            k = i / 10
            u = 0.37 - 0.74 * k + sw * math.sin(k * math.pi)
            v = 0.012 * math.sin(i * 1.9 + t * 3.0) + (0.025 if i in (0, 10) else 0)
            pts.append((u, v))
        return pts

    def cloak(self, t):
        sw = 0.02 * math.sin(t * 2.3 + 1)
        right = [(0.12, 1.07), (0.15, 1.0), (0.175, 0.9), (0.165, 0.8), (0.21, 0.755), (0.28, 0.71),
                 (0.3, 0.6), (0.33 + sw, 0.3)]
        left = [(-0.33 + sw, 0.3), (-0.3, 0.6), (-0.28, 0.71), (-0.21, 0.755), (-0.165, 0.8),
                (-0.18, 0.9), (-0.14, 0.99), (-0.04, 1.04)]
        return smooth(right + self.hem(t) + left, keep=(0,))

    def mantle(self, t):
        top = [(-0.11, 0.8), (0.11, 0.8), (0.22, 0.765), (0.3, 0.7), (0.325, 0.62)]
        edge = []
        n = 6
        for i in range(n * 2 + 1):
            k = i / (n * 2)
            u = 0.325 - 0.65 * k
            base = 0.6 - 0.06 * math.sin(k * math.pi)
            v = base - (0.03 if i % 2 else 0.0) + 0.005 * math.sin(t * 2.5 + i)
            edge.append((u, v))
        return smooth(top + edge + [(-0.325, 0.62), (-0.3, 0.7), (-0.22, 0.765)], it=2), edge

    def sleeve(self, ang):
        hx, hy = self.hand(ang)
        sx, sy = 0.25, 0.7
        dx, dy = hx - sx, hy - sy
        L = math.hypot(dx, dy) + 1e-6
        dx, dy = dx / L, dy / L
        nx, ny = -dy, dx
        if ny < 0:
            nx, ny = -nx, -ny
        wx, wy = hx - dx * 0.045, hy - dy * 0.045
        self.cuff_pts = [(wx + nx * 0.065 + dx * 0.01, wy + ny * 0.065 - 0.01),
                         (wx - nx * 0.08 - dx * 0.01, wy - ny * 0.08 - 0.05)]
        return smooth([(sx + nx * 0.05, sy + ny * 0.05), (wx + nx * 0.03, wy + ny * 0.03),
                       (wx + nx * 0.065 + dx * 0.01, wy + ny * 0.065 - 0.01),
                       (wx - nx * 0.08 - dx * 0.01, wy - ny * 0.08 - 0.05),
                       (wx - nx * 0.03, wy - ny * 0.03), (sx - nx * 0.07, sy - ny * 0.07)], it=2)

    def hand(self, ang):
        return self.hand_pos

    def staff(self, ang):
        hx, hy = self.hand(ang)
        top = (hx + math.sin(ang) * 0.6, hy + math.cos(ang) * 0.6)
        bot = (hx - math.sin(ang) * 0.5, hy - math.cos(ang) * 0.5)
        return bot, top

    # -------------------------------------------------- drawing
    def draw(self, img, t, staff_ang=0.05, glow=1.0, light=(1.0, -0.4)):
        s = self.s
        _, yy = coords()
        vfield = np.clip((self.y - yy) / s, 0, 1)[..., None]
        lw = lambda k: max(0.8, s * k)  # noqa: E731

        body = Pen()
        body.poly(self.Ps(self.cloak(t)))
        m = body.mask()
        over(img, col(CLOAK) * (0.5 + 0.9 * vfield), m)

        # rim light around the silhouette (key + counter light)
        dx = max(1, int(round(abs(light[0]) * s * 0.011)))
        dy = int(round(light[1] * s * 0.011))
        r1 = np.clip(m - np.roll(np.roll(m, -dx, 1), -dy, 0), 0, 1)
        r2 = np.clip(m - np.roll(np.roll(m, dx, 1), -dy, 0), 0, 1)
        add(img, self.rim, (r1 * 1.4 + blur(r1, 3 + s * 0.008) * 0.6) * glow)
        add(img, self.rim2, r2 * 0.9 * glow)

        front = self.facing == "front"
        if front:
            # teal inner robe in the cloak's opening, with gold piping
            rp = Pen()
            robe = [(-0.05, 0.6), (0.05, 0.6), (0.15, 0.0), (-0.13, 0.0)]
            rp.poly(self.Ps(robe))
            rm = rp.mask() * m
            over(img, col(ROBE) * (0.6 + 0.8 * vfield), rm)
            pp = Pen()
            pp.line(self.Ps([(-0.05, 0.6), (-0.13, 0.0)]), lw(0.005))
            pp.line(self.Ps([(0.05, 0.6), (0.15, 0.0)]), lw(0.005))
            pp.line(self.Ps([(0.0, 0.38), (0.01, 0.0)]), lw(0.003))
            pm = pp.mask() * m
            add(img, GOLD, pm * 1.0 * glow)
            # belt gem where the robe gathers
            gp = Pen()
            g = self.P(0.0, 0.44)
            r = s * 0.016
            gp.poly([(g[0], g[1] - r * 1.4), (g[0] + r, g[1]), (g[0], g[1] + r * 1.4), (g[0] - r, g[1])])
            gm = gp.mask()
            add(img, (1.0, 0.35, 0.75), (gm * 1.4 + blur(gm, 4) * 1.0) * glow)

        # star-chart embroidery on the cloak
        pts = self.Ps(STAR_DOTS)
        lp = Pen()
        for a_, b_ in STAR_LINKS:
            lp.line([pts[a_], pts[b_]], lw(0.0025))
        dp = Pen()
        for i, p in enumerate(pts):
            dp.dot(p[0], p[1], max(1.0, s * 0.006 * (1 + 0.3 * math.sin(t * 3 + i))))
        dm = dp.mask() * m
        add(img, (0.5, 0.8, 1.0), (lp.mask() * m * 0.4 + dm * 1.2) * glow)
        add(img, (0.4, 0.7, 1.0), blur(dm, 2 + s * 0.004) * 1.0 * glow)
        # gold hem
        hp = Pen()
        hp.line(self.Ps(self.hem(t)), lw(0.008))
        hm = hp.mask()
        add(img, GOLD, (hm * 1.1 + blur(hm, 3) * 0.5) * glow)

        # mantle (capelet) over the shoulders
        mp = Pen()
        poly, edge = self.mantle(t)
        mp.poly(self.Ps(poly))
        mm = mp.mask()
        over(img, col(MANTLE) * (0.35 + 0.8 * vfield), mm)
        ep = Pen()
        ep.line(self.Ps(edge), lw(0.007))
        em = ep.mask()
        add(img, GOLD, (em * 1.1 + blur(em, 3) * 0.6) * glow)
        tp = Pen()
        for i in range(1, len(edge), 2):
            u, v = edge[i]
            q = self.P(u, v)
            tp.dot(q[0], q[1], lw(0.007))
        tm = tp.mask()
        add(img, (1.0, 0.45, 0.85), (tm * 1.5 + blur(tm, 4) * 1.2) * glow)
        r3 = np.clip(mm - np.roll(np.roll(mm, -dx, 1), -dy, 0), 0, 1)
        add(img, self.rim, r3 * 0.9 * glow)

        # the hood: its own cowl laid over the mantle, lit a shade warmer, with a crease
        hp2 = Pen()
        hood = [(0.12, 1.07), (0.15, 1.0), (0.18, 0.9), (0.17, 0.8), (0.12, 0.745), (0.0, 0.725),
                (-0.12, 0.745), (-0.17, 0.8), (-0.185, 0.9), (-0.14, 0.99), (-0.04, 1.04)]
        hp2.poly(self.Ps(smooth(hood, it=2, keep=(0,))))
        hdm = hp2.mask()
        over(img, (col(CLOAK) * 0.6 + col(MANTLE) * 0.5) * (0.55 + 0.7 * vfield), hdm)
        r4 = np.clip(hdm - np.roll(np.roll(hdm, -dx, 1), -dy, 0), 0, 1)
        add(img, self.rim, r4 * 1.3 * glow)
        cp = Pen()
        cp.line(self.Ps([(0.115, 1.05), (0.13, 0.98), (0.11, 0.92)]), lw(0.004))
        cp.line(self.Ps([(-0.13, 0.76), (0.0, 0.745), (0.13, 0.76)]), lw(0.005))
        cpm = cp.mask()
        add(img, self.rim, cpm * 0.6 * glow)
        add(img, GOLD, cpm * hdm * 0.4 * glow)

        if front:
            self._face(img, t, glow)
        else:
            bp = Pen()
            c = self.P(0.0, 0.66)
            BACK_SIGIL.draw(bp, c[0], c[1], s * 0.1, rot=t * 0.3, width=lw(0.004))
            bm = bp.mask() * mm
            add(img, (0.4, 0.9, 1.0), (bm * 1.1 + blur(bm, 3) * 0.8) * glow)

        self._arm_and_staff(img, t, staff_ang, glow, vfield)
        return m

    def _face(self, img, t, glow):
        s = self.s
        fp = Pen()
        c = self.P(0.0, 0.86)
        fp.ellipse(c[0], c[1], s * 0.078, s * 0.088)
        fm = fp.mask()
        over(img, (0.0, 0.0, 0.015), fm)
        # gold-embroidered hood rim
        hr = Pen()
        ring = [(c[0] + s * 0.086 * math.cos(a), c[1] + s * 0.096 * math.sin(a)) for a in np.linspace(0, math.tau, 64)]
        hr.line(ring, max(1.0, s * 0.007))
        hrm = hr.mask()
        add(img, GOLD, (hrm * 0.9 + blur(hrm, 3) * 0.5) * glow)
        # chrome visor-mask
        vp = Pen()
        mc = self.P(0.0, 0.845)
        vp.ellipse(mc[0], mc[1], s * 0.058, s * 0.07)
        vm = vp.mask()
        _, yy = coords()
        xx, _ = coords()
        v = 1 - 2 * np.clip((yy - (mc[1] - s * 0.07)) / (s * 0.14), 0, 1)
        v = v * 0.9 + (xx - mc[0]) / (s * 0.058) * 0.12
        over(img, chrome_env(v) * 0.85, vm)
        # sight-slit
        sl = Pen()
        a = self.P(-0.05, 0.852)
        b = self.P(0.05, 0.852)
        sl.line([a, b], max(1.0, s * 0.009))
        slm = sl.mask() * vm
        pulse = 0.85 + 0.15 * math.sin(t * 4.0)
        add(img, (0.35, 1.0, 1.0), (slm * 2.0 + blur(slm, 2 + s * 0.006) * 1.6) * pulse * glow)
        # brow star
        bs = Pen()
        b = self.P(0.0, 0.893)
        r = s * 0.013 * (1 + 0.15 * math.sin(t * 4))
        bs.poly([(b[0], b[1] - r * 1.8), (b[0] + r * 0.4, b[1]), (b[0], b[1] + r * 1.8), (b[0] - r * 0.4, b[1])])
        bs.poly([(b[0] - r * 1.2, b[1]), (b[0], b[1] + r * 0.4), (b[0] + r * 1.2, b[1]), (b[0], b[1] - r * 0.4)])
        bm = bs.mask()
        add(img, (1.0, 0.75, 0.4), (bm * 1.6 + blur(bm, 3) * 1.0) * glow)
        # violet underglow inside the hood
        add(img, (0.5, 0.2, 1.0), blur(fm, s * 0.02) * fm * (1 - vm) * 0.8)

    def _arm_and_staff(self, img, t, ang, glow, vfield):
        s = self.s
        hx, hy = self.hand(ang)
        # staff: chrome shaft in front of the cloak
        bot, top = self.staff(ang)
        sp = Pen()
        sp.line(self.Ps([bot, top]), max(1.5, s * 0.011))
        sm = sp.mask()
        over(img, (0.75, 0.72, 0.9), sm)
        add(img, (0.4, 0.9, 1.0), sm * 0.3)
        # crescent cradle
        tx, ty = self.P(*top)
        cr = Pen()
        R = s * 0.055
        arc_o = [(tx + R * math.cos(a), ty + R * math.sin(a) * 1.1) for a in np.linspace(0.15 * math.pi, 0.85 * math.pi, 20)]
        arc_i = [(tx + R * 0.72 * math.cos(a), ty - R * 0.15 + R * 0.75 * math.sin(a)) for a in np.linspace(0.85 * math.pi, 0.15 * math.pi, 20)]
        cr.poly(rot(arc_o + arc_i, tx, ty, ang))
        cm = cr.mask()
        over(img, chrome_env(np.full(cm.shape, 0.2, np.float32)), cm)
        add(img, (1, 1, 1), cm * 0.2)
        # the prism crystal
        r = s * 0.04
        cx, cy = tx, ty - r * 0.3
        pts = [(cx, cy - r * 1.9), (cx + r * 0.6, cy - r * 0.4), (cx + r * 0.45, cy + r * 0.7),
               (cx, cy + r * 1.1), (cx - r * 0.45, cy + r * 0.7), (cx - r * 0.6, cy - r * 0.4)]
        pts = rot(pts, tx, ty, ang)
        c0 = rot([(cx, cy)], tx, ty, ang)[0]
        f = Facets()
        f.poly(pts, (0.55, 0.95, 1.0), 1.0)
        f.poly([pts[0], pts[1], c0], (0.95, 1.0, 1.0), 1.0)
        f.poly([pts[0], c0, pts[5]], (0.45, 0.65, 1.0), 1.0)
        f.poly([pts[2], pts[3], pts[4], c0], (0.6, 0.4, 1.0), 0.95)
        a = f.composite(img, gain=1.2)
        pulse = 0.85 + 0.15 * math.sin(t * 5.0)
        g1, g2 = min(r * 0.6, 14.0), min(r * 2.0, 40.0)
        add(img, (0.45, 0.9, 1.0), (blur(a, g1) * 1.0 + blur(a, g2) * 0.7) * pulse * glow)
        # sleeve and hand
        arm = Pen()
        arm.poly(self.Ps(self.sleeve(ang)))
        am = arm.mask()
        over(img, col(CLOAK) * (0.6 + 0.9 * vfield), am)
        cuff = Pen()
        c0, c1 = self.cuff_pts
        mid = ((c0[0] + c1[0]) / 2 - 0.012, (c0[1] + c1[1]) / 2 - 0.01)
        cuff.line(self.Ps([c0, mid, c1]), max(1.0, s * 0.008))
        cfm = cuff.mask()
        add(img, GOLD, cfm * 1.1 * glow)
        ra = np.clip(am - np.roll(am, -max(1, int(s * 0.01)), 1), 0, 1)
        add(img, self.rim, ra * 1.2 * glow)
        hp = Pen()
        h = self.P(hx, hy)
        hp.ellipse(h[0], h[1], s * 0.021, s * 0.017)
        hm = hp.mask()
        over(img, (0.5, 0.38, 0.58), hm)
        add(img, (0.5, 0.85, 1.0), hm * 0.25)

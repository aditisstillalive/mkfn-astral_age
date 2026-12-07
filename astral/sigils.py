"""Sigils: seeded magic circles (rings, star polygons, rune bands, orbit beads) as stroked masks.

Each sigil is generated in its own polar space, then rotated, squashed (for floor or tilted
circles) and stroked, so the same design can float as a halo or lie flat on the ground.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .core import Pen

TAU = math.tau


@lru_cache(maxsize=64)
def rune_set(seed, count):
    """Original rune shapes: 2-3 strokes on a 3x4 lattice each."""
    rng = np.random.default_rng(seed)
    runes = []
    for _ in range(count):
        strokes = []
        for _ in range(rng.integers(2, 4)):
            k = rng.integers(2, 4)
            pts = [(float(rng.integers(0, 3)) / 2 - 0.5, float(rng.integers(0, 4)) / 3 - 0.5) for _ in range(k)]
            strokes.append(pts)
        runes.append(strokes)
    return runes


class Sigil:
    def __init__(self, seed, points=7, step=3, rings=3, runes=24, inner_points=None):
        self.seed = seed
        self.points = points
        self.step = step
        self.rings = rings
        self.runes = rune_set(seed, runes)
        self.inner = inner_points or (points - 1 if points > 4 else 6)

    def draw(self, pen: Pen, cx, cy, R, rot=0.0, squash=1.0, tilt=0.0, width=2.4, progress=1.0):
        """Stroke the sigil. progress (0..1) builds it up from the centre outwards."""
        ct, st = math.cos(tilt), math.sin(tilt)

        def P(r, a):
            x, y = r * math.cos(a + rot), r * math.sin(a + rot) * squash
            return (cx + x * ct - y * st, cy + x * st + y * ct)

        def circle(r, n=144, a0=0.0, a1=TAU):
            return [P(r, a0 + (a1 - a0) * i / n) for i in range(n + 1)]

        w = width
        stages = []
        # outer double ring
        stages.append(lambda: (pen.line(circle(R), w * 1.3), pen.line(circle(R * 0.93), w * 0.7)))

        # rune band between R*0.78 and R*0.9
        def rune_band():
            n = len(self.runes)
            for i, rune in enumerate(self.runes):
                a = TAU * i / n
                s = R * 0.07
                rc = R * 0.855
                for stroke in rune:
                    pts = []
                    for gx, gy in stroke:
                        # rune local x = tangent, y = radial
                        rr = rc - gy * s * 1.4
                        aa = a + gx * s / rc * 1.4
                        pts.append(P(rr, aa))
                    pen.line(pts, w * 0.55)
            pen.line(circle(R * 0.78), w * 0.8)
        stages.append(rune_band)

        # star polygon {points/step}
        def star():
            n, k = self.points, self.step
            verts = [P(R * 0.78, TAU * i / n - math.pi / 2) for i in range(n)]
            order = [(i * k) % n for i in range(n + 1)]
            pen.line([verts[j] for j in order], w)
            for v in verts:
                pen.dot(v[0], v[1], w * 1.6)
        stages.append(star)

        # inner polygon, inner ring and orbit beads
        def inner():
            m = self.inner
            r = R * 0.42
            verts = [P(r, TAU * i / m + math.pi / m) for i in range(m)]
            pen.line(verts + [verts[0]], w * 0.8)
            pen.line(circle(R * 0.3), w * 0.7)
            for i in range(m * 2):
                a = TAU * i / (m * 2)
                p0, p1 = P(R * 0.3, a), P(R * 0.42, a)
                pen.line([p0, p1], w * 0.4)
            for i in range(self.points):
                a = TAU * (i + 0.5) / self.points - math.pi / 2
                b = P(R * 0.62, a)
                pen.dot(b[0], b[1], w * 1.2)
        stages.append(inner)

        # eye of the sigil: a small four-pointed star
        def heart():
            s = R * 0.16
            pts = [P(s, 0), P(s * 0.25, TAU / 8), P(s, TAU / 4), P(s * 0.25, 3 * TAU / 8),
                   P(s, TAU / 2), P(s * 0.25, 5 * TAU / 8), P(s, 3 * TAU / 4), P(s * 0.25, 7 * TAU / 8)]
            pen.poly(pts)
        stages.append(heart)

        if self.rings > 3:
            stages.append(lambda: pen.line(circle(R * 1.12), w * 0.5))

        order = [4, 3, 2, 1, 0] + ([5] if len(stages) > 5 else [])
        if R < 60:
            # small sigils: runes and the inner lattice blur into a disc at thumbnail size,
            # so keep only the bold reading parts (ring, star polygon, heart)
            order = [4, 2, 0]
        shown = progress * len(order)
        for k, idx in enumerate(order):
            if k < shown:
                stages[idx]()
        return pen


def sigil_mask(sig: Sigil, cx, cy, R, **kw):
    pen = Pen()
    sig.draw(pen, cx, cy, R, **kw)
    return pen.mask()


NINE = [Sigil(100 + i, points=p, step=s, runes=r) for i, (p, s, r) in enumerate(
    [(5, 2, 18), (7, 2, 21), (7, 3, 24), (8, 3, 24), (9, 2, 27), (9, 4, 27), (6, 1, 18), (10, 3, 30), (11, 4, 33)])]

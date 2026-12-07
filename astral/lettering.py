"""Lettering: an original italic stroke alphabet, chrome title type and neon caption type.

Glyphs live on a 4 x 6 grid (y down). Text is stroked onto supersampled masks, then filled
with an 80s chrome ramp (sky / horizon flash / dark band / warm ground) or a neon glow.
"""
from __future__ import annotations

import numpy as np

from .core import Pen, add, blur, coords, col, over
from .cosmos import chrome_env

O = [(1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0)]
P = [(0, 6), (0, 0), (3, 0), (4, 1), (4, 2), (3, 3), (0, 3)]
GLYPHS = {
    "A": [[(0, 6), (0, 2), (2, 0), (4, 2), (4, 6)], [(0, 3.6), (4, 3.6)]],
    "B": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)], [(0, 0), (3, 0), (4, 1), (4, 2), (3, 3)]],
    "C": [[(4, 1), (3, 0), (1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5)]],
    "D": [[(0, 0), (0, 6), (2.5, 6), (4, 4.5), (4, 1.5), (2.5, 0), (0, 0)]],
    "E": [[(4, 0), (0, 0), (0, 6), (4, 6)], [(0, 3), (3, 3)]],
    "F": [[(4, 0), (0, 0), (0, 6)], [(0, 3), (3, 3)]],
    "G": [[(4, 1), (3, 0), (1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 3.3), (2.2, 3.3)]],
    "H": [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]],
    "I": [[(1, 0), (3, 0)], [(2, 0), (2, 6)], [(1, 6), (3, 6)]],
    "J": [[(4, 0), (4, 5), (3, 6), (1, 6), (0, 5)]],
    "K": [[(0, 0), (0, 6)], [(4, 0), (0, 3.6)], [(1.4, 2.7), (4, 6)]],
    "L": [[(0, 0), (0, 6), (4, 6)]],
    "M": [[(0, 6), (0, 0), (2, 3), (4, 0), (4, 6)]],
    "N": [[(0, 6), (0, 0), (4, 6), (4, 0)]],
    "O": [O],
    "P": [P],
    "Q": [O, [(2.6, 4.6), (4, 6)]],
    "R": [P, [(2, 3), (4, 6)]],
    "S": [[(4, 1), (3, 0), (1, 0), (0, 1), (0, 2), (1, 3), (3, 3), (4, 4), (4, 5), (3, 6), (1, 6), (0, 5)]],
    "T": [[(0, 0), (4, 0)], [(2, 0), (2, 6)]],
    "U": [[(0, 0), (0, 5), (1, 6), (3, 6), (4, 5), (4, 0)]],
    "V": [[(0, 0), (2, 6), (4, 0)]],
    "W": [[(0, 0), (1, 6), (2, 3), (3, 6), (4, 0)]],
    "X": [[(0, 0), (4, 6)], [(4, 0), (0, 6)]],
    "Y": [[(0, 0), (2, 3), (4, 0)], [(2, 3), (2, 6)]],
    "Z": [[(0, 0), (4, 0), (0, 6), (4, 6)]],
    "1": [[(1, 1), (2, 0), (2, 6)], [(1, 6), (3, 6)]],
    "9": [[(4, 3), (1, 3), (0, 2), (0, 1), (1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6)]],
    "-": [[(1, 3), (3, 3)]],
    ".": [[(2, 6), (2, 6)]],
    ",": [[(2, 5.6), (1.5, 7)]],
    ":": [[(2, 1.8), (2, 1.8)], [(2, 5.2), (2, 5.2)]],
    "'": [[(2, 0), (2, 1.6)]],
    "!": [[(2, 0), (2, 4)], [(2, 6), (2, 6)]],
    "*": [[(2, 1), (2, 5)], [(0.3, 2), (3.7, 4)], [(3.7, 2), (0.3, 4)]],   # a little star
}
NARROW = {"I": 3.0, ".": 2.4, ":": 2.4, "'": 2.4, "!": 2.4, ",": 2.4, "1": 3.4}
NARROW_SHIFT = {"I": -1.0, ".": -1.5, ":": -1.5, "'": -1.5, "!": -1.5, ",": -1.0, "1": -0.7}
SLANT = 0.22
ADV = 5.4
SPACE = 3.4


def text_width(text, size, track=0.0):
    u = size / 6.0
    w = 0.0
    for ch in text:
        if ch == " ":
            w += SPACE * u
        else:
            w += (NARROW.get(ch, ADV) + track) * u
    return w - track * u - (ADV - 4) * u


def stroke_text(pen: Pen, text, x, y, size, weight=0.16, track=0.0, align="center", slant=SLANT):
    """Stroke `text` with its cap top at y. Returns (x0, y0, x1, y1) bbox."""
    u = size / 6.0
    tw = text_width(text, size, track)
    if align == "center":
        x -= tw / 2
    cx = x
    for ch in text.upper():
        if ch == " ":
            cx += SPACE * u
            continue
        strokes = GLYPHS.get(ch)
        if strokes is None:
            cx += ADV * u
            continue
        off = NARROW_SHIFT.get(ch, 0.0) * u
        for s in strokes:
            pts = [(cx + off + (gx + (6 - gy) * slant) * u, y + gy * u) for gx, gy in s]
            pen.line(pts, max(1.0, size * weight))
        cx += (NARROW.get(ch, ADV) + track) * u
    return (x, y, x + tw, y + size)


def chrome_title(img, lines, t, glow=(1.0, 0.25, 0.85), sheen_speed=0.35, outline=(0.3, 0.9, 1.0)):
    """lines: [(text, x_center, y_top, size, weight)]. Chrome fill + neon outline + travelling glint."""
    for text, x, y, size, weight in lines:
        pen = Pen()
        x0, y0, x1, y1 = stroke_text(pen, text, x, y, size, weight=weight)
        m = pen.mask()
        pen2 = Pen()
        stroke_text(pen2, text, x, y, size, weight=weight * 1.65)
        fat = pen2.mask()
        # neon outline and drop glow
        add(img, glow, blur(fat, 10) * 1.1 + blur(fat, 30) * 0.7)
        over(img, (0.03, 0.0, 0.08), np.clip(fat * 1.2, 0, 1))
        add(img, outline, np.clip(fat - m, 0, 1) * 1.1)
        # chrome ramp: top of glyph reflects sky, bottom reflects ground
        _, yy = coords()
        xx, _ = coords()
        v = 1.0 - 2.0 * (yy - y0) / max(1.0, (y1 - y0))
        v = v * 0.95 + (xx - x0) / max(1.0, x1 - x0) * 0.08
        cimg = chrome_env(v)
        over(img, cimg, m)
        # travelling glint
        gx = x0 + ((t * sheen_speed) % 1.4 - 0.2) * (x1 - x0 + 200)
        streak = np.exp(-(((xx - gx) + (yy - y0) * 0.6) / 18.0) ** 2)
        add(img, (1.4, 1.3, 1.4), m * streak)
        sp = Pen(1)
        sp.line([(gx - 24, y0 + size * 0.15), (gx + 24, y0 + size * 0.15)], 2)
        sp.line([(gx, y0 + size * 0.15 - 24), (gx, y0 + size * 0.15 + 24)], 2)
        sm = sp.mask()
        add(img, (1.0, 0.95, 1.0), sm * 1.4 + blur(sm, 5) * 1.5)
    return img


def caption(img, text, y, t_in, size=34, color=(1.0, 0.85, 0.55), glow=(1.0, 0.35, 0.7),
            weight=0.15, x=None, reveal_rate=26.0, track=0.4):
    """Neon caption with a typewriter reveal. t_in = seconds since the caption started."""
    from .core import W
    n = int(max(0.0, t_in) * reveal_rate)
    shown = text[:n]
    if not shown.strip():
        return img
    x = W / 2 if x is None else x
    full_w = text_width(text, size, track)
    pen = Pen()
    stroke_text(pen, shown, x - full_w / 2, y, size, weight=weight, track=track, align="left")
    m = pen.mask()
    back = Pen()
    stroke_text(back, shown, x - full_w / 2, y, size, weight=weight * 2.6, track=track, align="left")
    bm = blur(back.mask(), 3)
    over(img, (0.02, 0.0, 0.05), np.clip(bm * 0.85, 0, 0.85))
    add(img, glow, blur(m, 5) * 0.9 + blur(m, 16) * 0.5)
    over(img, np.asarray(color, np.float32) * 1.15, m)
    return img

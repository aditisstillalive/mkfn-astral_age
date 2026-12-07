"""Shots: the eight scenes of ASTRAL AGE, Episode I "The Ninth Sigil", and the timeline.

Each shot is a function of local time t (seconds) returning an HDR frame. Shots are 6 s long,
so the keyframe sheet's samples ((i + 0.5) * D / 8) each land mid-shot, inside a moving scene.
"""
from __future__ import annotations

import math

import numpy as np

from . import core
from .core import H, W, Pen, add, blank, blur, camera, col, coords, ease, neon, over, smoothstep, vgradient
from .cosmos import fbm, nebula, planet, stars
from .figures import Facets, crystal, crystal_king, oracle, pyramid, serpent
from .wayfarer import Oriel
from .lettering import caption, chrome_title
from .sigils import NINE, Sigil

SHOT_LEN = 6.0
XFADE = 0.4

# palettes: (deep, mid, hot, accent)
PAL_ORCHID = ((0.10, 0.02, 0.22), (0.85, 0.12, 0.62), (1.0, 0.75, 0.9), (0.10, 0.55, 0.85))
PAL_ABYSS = ((0.01, 0.05, 0.15), (0.10, 0.45, 0.80), (0.75, 1.0, 1.0), (0.55, 0.15, 0.85))
PAL_EMBER = ((0.14, 0.02, 0.10), (1.0, 0.35, 0.15), (1.0, 0.9, 0.6), (0.75, 0.1, 0.7))
PAL_DAWN = ((0.12, 0.04, 0.18), (1.0, 0.45, 0.45), (1.0, 0.92, 0.7), (0.2, 0.75, 0.8))
PAL_VIOLET = ((0.05, 0.02, 0.14), (0.55, 0.2, 0.95), (0.95, 0.8, 1.0), (1.0, 0.3, 0.6))


# ---------------------------------------------------------------- shared scenery
def neon_grid(img, horizon, color, t, speed=0.8, spacing=1.0, fade=1.0, cam_h=1.0):
    x, y = coords()
    below = y > horizon + 1
    dy = np.maximum(y - horizon, 1.0)
    f = 380.0
    z = cam_h * f / dy                      # depth
    xw = (x - W / 2) * z / f                # world x
    pix = z / f                             # world units per pixel
    gx = np.abs(((xw / spacing) % 1.0) - 0.5) * spacing
    lx = np.exp(-(((0.5 * spacing - gx) / (pix * 1.3)) ** 2))
    gz = np.abs((((z + t * speed) / spacing) % 1.0) - 0.5) * spacing
    dz_pix = z * z / (cam_h * f)            # depth per pixel
    lz = np.exp(-(((0.5 * spacing - gz) / (dz_pix * 1.3 + 1e-3)) ** 2))
    g = np.clip(lx + lz, 0, 1.3) * below * np.clip(dy / 260.0, 0.15, 1.0) ** 0.6 * fade
    add(img, color, g * 1.25)
    add(img, color, blur(g, 3) * 0.9)
    add(img, color, np.exp(-np.abs(y - horizon) / 6.0) * 0.8 * fade)   # horizon line
    return img


def floor(img, horizon, top=(0.08, 0.0, 0.14), bottom=(0.02, 0.0, 0.04)):
    _, y = coords()
    k = np.clip((y - horizon) / (H - horizon), 0, 1)[..., None]
    c = col(top) * (1 - k) + col(bottom) * k
    m = (y > horizon).astype(np.float32)
    return over(img, c, m)


def ridge(img, horizon, seed, height, color, rim, rough=5, x_shift=0.0):
    """Mountain silhouette sitting on the horizon with a neon rim."""
    prof = fbm(64, W, seed, base=rough, octaves=4)[32]
    x, y = coords()
    tops = horizon - (prof - prof.min()) / (prof.max() - prof.min() + 1e-6) * height
    tops = np.roll(tops, int(x_shift))
    m = smoothstep(-1.0, 1.0, y - tops[None, :]) * (y <= horizon + 2)
    over(img, color, m)
    edge = np.exp(-np.abs(y - tops[None, :]) / 1.6) * (y < horizon)
    add(img, rim, edge * 1.1 + blur(edge, 4) * 0.8)
    return img


def floor_sigil(img, sig, cx, cy, R, t, color, squash=0.28, prog=1.0, gain=1.0):
    m = Pen()
    sig.draw(m, cx, cy, R, rot=t * 0.5, squash=squash, width=2.2, progress=prog)
    mm = m.mask()
    neon(img, mm * gain, color, widths=(3.0, 10.0, 28.0), gains=(0.65, 0.45, 0.28))
    return img


def sparkles(img, seed, t, n, box, color=(1.0, 0.9, 1.0), rise=30.0, size=1.6):
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    px = rng.uniform(x0, x1, n)
    py = rng.uniform(y0, y1, n)
    ph = rng.uniform(0, 6.28, n)
    sp = rng.uniform(0.5, 1.5, n)
    pen = Pen(1)
    for i in range(n):
        yy = y0 + ((py[i] - y0 - t * rise * sp[i]) % (y1 - y0))
        xx = px[i] + 8 * math.sin(t * sp[i] + ph[i])
        a = 0.5 + 0.5 * math.sin(t * 4 * sp[i] + ph[i])
        pen.dot(xx, yy, size * (0.6 + a), fill=int(160 + 95 * a))
    m = pen.mask()
    add(img, color, m * 1.6 + blur(m, 3) * 1.6)
    return img


def god_rays(img, cx, cy, t, color, seed=3, gain=0.6, n=48, reach=900.0):
    x, y = coords()
    ang = np.arctan2(y - cy, x - cx)
    r = np.hypot(x - cx, y - cy)
    rng = np.random.default_rng(seed)
    a = np.zeros_like(ang)
    for k in range(1, 6):
        a += np.sin(ang * rng.integers(3, 23) + rng.uniform(0, 6.28) + t * 0.15 * k) * (0.6 / k)
    rays = np.clip(a, 0, None) ** 2 * np.exp(-r / reach)
    add(img, color, rays * gain)
    return img


def captions(img, lines, t, start=0.35, y0=1150, size=38, gap=12, color=(1.0, 0.88, 0.6), glow=(1.0, 0.3, 0.75)):
    """Two-line caption block, typed in line by line, on a soft dark plate so it never fights the floor art."""
    tt = t - start
    _, y = coords()
    top = y0 - 16                                  # y0 is the cap top of the first line
    bottom = y0 + len(lines) * (size + gap) + 6
    plate = smoothstep(top - 50, top, y) * (1 - smoothstep(bottom, bottom + 60, y))
    img *= (1 - 0.62 * plate)[..., None]
    for i, text in enumerate(lines):
        caption(img, text, y0 + i * (size + gap), tt - i * 0.55, size=size, color=color, glow=glow)
    return img


def sigil_chain(img, cx, cy, rad, t, lit, squash=1.0, R=26, phase=0.0, dim_idx=None, colors=None):
    """The nine sigils on a ring; `lit` = how many glow (fractional for a build-up)."""
    for i, sg in enumerate(NINE):
        a = -math.pi / 2 + math.tau * i / 9 + phase
        sx, sy = cx + rad * math.cos(a), cy + rad * math.sin(a) * squash
        p = Pen()
        level = float(np.clip(lit - i, 0, 1))
        if dim_idx is not None and i == dim_idx:
            level = 0.18 + 0.12 * math.sin(t * 9)
        sg.draw(p, sx, sy, R, rot=t * (0.6 if i % 2 else -0.6), width=max(2.0, R * 0.07))
        m = p.mask()
        c = (colors[i % len(colors)] if colors else ((0.4, 0.95, 1.0) if i % 2 else (1.0, 0.45, 0.9)))
        # dark medallion backing keeps the glyph crisp against bright skies
        disc = Pen(1)
        disc.ellipse(sx, sy, R * 1.08, R * 1.08)
        over(img, (0.02, 0.0, 0.06), blur(disc.mask(), 2) * 0.55)
        if level > 0.02:
            neon(img, m * level, c, widths=(1.5, 5.0), gains=(0.55, 0.3))
            add(img, c, blur(m, R * 0.6) * 0.25 * level)
        else:
            add(img, (0.3, 0.3, 0.5), m * 0.25)
    return img


# ---------------------------------------------------------------- 1. THE WAYFARER (title)
def shot_wayfarer(t):
    img = nebula(41, PAL_ORCHID, t, pan=(4.0, -10.0), zoom0=1.05, gain=0.78)
    stars(img, 11, t, density=0.9)
    planet(img, 590, 500, 92, base=(0.35, 0.25, 0.65), band=(1.0, 0.5, 0.85), t=t, seed=7)
    horizon = 960
    ridge(img, horizon, 21, 150, (0.06, 0.01, 0.12), (1.0, 0.35, 0.8), x_shift=0)
    floor(img, horizon)
    neon_grid(img, horizon, (1.0, 0.2, 0.75), t, speed=0.5)
    # the whole tableau sits 80 px higher than pass 2 so the floor sigil clears the caption plate
    hx, hy = 350, 575
    p = Pen()
    NINE[4].draw(p, hx, hy, 250, rot=t * 0.22, width=2.6, progress=min(1.0, 0.55 + t * 0.25))
    neon(img, p.mask(), (0.35, 0.9, 1.0), widths=(3, 10, 30), gains=(0.65, 0.45, 0.28))
    floor_sigil(img, NINE[0], 360, 1072, 185, t, (1.0, 0.4, 0.9))
    god_rays(img, hx, hy, t, (0.8, 0.4, 1.0), gain=0.35)
    # the Star Serpent circles the Wayfarer's halo: the threat is promised in the first frame
    path = []
    for i in range(60):
        s = i / 59
        a = math.radians(150) + s * math.radians(225) + 0.12 * math.sin(t * 0.5)
        r = 300 + 18 * math.sin(s * 9 + t * 1.5)
        path.append((hx + r * math.cos(a), hy + r * 0.82 * math.sin(a)))
    serpent(img, path, t, width=34, head_scale=0.95,
            colors=((1.0, 0.4, 0.75), (1.0, 0.72, 0.3), (0.75, 0.35, 1.0)))
    shards = Facets()
    for i, (sx, sy, ang, L) in enumerate(((70, 500, -0.5, 70), (650, 700, 0.4, 84), (95, 820, 0.3, 54),
                                          (630, 380, -0.3, 46), (40, 660, 0.6, 40))):
        bob = 10 * math.sin(t * 1.2 + i)
        crystal(shards, sx, sy + bob, ang + 0.1 * math.sin(t + i), L, L * 0.34,
                [(0.4, 0.95, 1.0), (0.85, 0.5, 1.0), (1.0, 0.5, 0.8)][i % 3], alpha=0.92)
    sa = shards.composite(img, gain=1.15)
    add(img, (0.5, 0.7, 1.0), blur(sa, 6) * 0.6)
    oriel = Oriel(350, 1070, 580, rim=(1.0, 0.35, 0.85))
    oriel.draw(img, t, staff_ang=0.06)
    sparkles(img, 5, t, 60, (40, 440, 680, 1100))
    img = camera(img, zoom=1.0 + 0.03 * ease(t / SHOT_LEN), cy=H / 2 + 20)
    chrome_title(img, [("ASTRAL", 352, 70, 100, 0.15), ("AGE", 352, 196, 100, 0.15)], t)
    captions(img, ["EPISODE I", "THE NINTH SIGIL"], t, start=0.2, y0=1172, size=34, gap=10)
    return img


# ---------------------------------------------------------------- 2. THE NINE SIGILS WAKE
def shot_pyramid(t):
    img = vgradient([(0.0, (0.02, 0.0, 0.08)), (0.32, (0.18, 0.03, 0.3)), (0.5, (0.7, 0.12, 0.45)),
                     (0.575, (1.1, 0.45, 0.4)), (0.58, (0.08, 0.0, 0.12)), (1.0, (0.02, 0.0, 0.04))])
    neb = nebula(52, PAL_VIOLET, t, pan=(-6, 0), gain=0.8)
    _, y = coords()
    top = np.clip(1 - y / 640, 0, 1)[..., None]
    img += neb * top
    stars(img, 12, t, region=np.clip(1 - y / 600, 0, 1))
    horizon = 740
    # striped sun behind the pyramid
    x, yy = coords()
    sc, sr = (360, 560), 270
    d = np.hypot(x - sc[0], yy - sc[1])
    disk = smoothstep(sr + 1, sr - 1, d) * (yy < horizon)
    k = np.clip((yy - (sc[1] - sr)) / (2 * sr), 0, 1)
    gap = (np.sin((yy - sc[1]) * 0.11 + t * 1.2) < (k * 2.2 - 1.3)) * (yy > sc[1] - 40)
    sun = col((1.25, 0.95, 0.35)) * (1 - k[..., None]) + col((1.15, 0.2, 0.6)) * k[..., None]
    over(img, sun, disk * (1 - gap))
    add(img, (1.0, 0.35, 0.55), blur(disk, 40) * 0.6)
    ridge(img, horizon, 33, 70, (0.1, 0.01, 0.15), (1.0, 0.4, 0.6), rough=7)
    floor(img, horizon, top=(0.12, 0.0, 0.18))
    neon_grid(img, horizon, (0.25, 0.85, 1.0), t, speed=1.4)
    # reflection streak of the sun on the floor
    refl = np.exp(-((x - 360) / 120) ** 2) * np.clip((y - horizon) / 40, 0, 1) * np.exp(-(y - horizon) / 260) * (y > horizon)
    add(img, (1.0, 0.4, 0.6), refl * 0.55)
    # chrome pyramid and its crystal beacon
    apex, bl, br, bc = (360, 400), (120, 745), (610, 745), (318, 772)
    pyramid(img, apex, bl, br, bc)
    beam = np.exp(-((x - 360) / (6 + 3 * math.sin(t * 6))) ** 2) * (y < apex[1])
    add(img, (0.5, 0.95, 1.0), beam * 1.6 + blur(beam, 12) * 1.2)
    ring = Pen()
    NINE[3].draw(ring, 360, 300 - 20 * math.sin(t * 0.8), 120, rot=t * 0.7, squash=0.25, width=2.0)
    neon(img, ring.mask(), (0.4, 0.95, 1.0))
    # the nine sigils wake one by one across the sky
    sigil_chain(img, 360, 400, 300, t, lit=1.5 + t * 1.35, squash=0.62, R=30, phase=0.0)
    oriel = Oriel(360, 1075 - 4 * abs(math.sin(t * 2.6)), 240, facing="back", rim=(1.0, 0.45, 0.7))
    sh = Pen()
    sh.ellipse(360, 1078, 70, 12)
    over(img, (0.0, 0.0, 0.0), blur(sh.mask(), 6) * 0.7)
    oriel.draw(img, t, staff_ang=0.1)
    img = camera(img, zoom=1.0 + 0.05 * ease(t / SHOT_LEN), cy=H / 2 - 40)
    captions(img, ["THE NINE SIGILS", "ARE WAKING"], t, y0=1150)
    return img


# ---------------------------------------------------------------- 3. THE GLASS ORACLE
def shot_oracle(t):
    img = nebula(63, PAL_ABYSS, t, pan=(0, 12), zoom0=1.1, gain=1.0)
    stars(img, 13, t, density=1.0)
    cx, cy = 360, 580 + 10 * math.sin(t * 0.9)
    god_rays(img, cx, cy, t, (0.4, 0.8, 1.0), seed=8, gain=0.9, reach=700)
    back = Pen()
    Sigil(31, points=12, step=5, runes=36, rings=4).draw(back, cx, cy, 345, rot=-t * 0.18, width=2.4)
    neon(img, back.mask(), (0.6, 0.35, 1.0), widths=(3, 10, 30))
    # orbiting crystal shards: back half first, then the mask, then the front half
    shards = []
    for i in range(10):
        a = t * 0.55 + math.tau * i / 10
        sx, sy = cx + 300 * math.cos(a), cy + 120 * math.sin(a) + 60
        shards.append((math.sin(a), sx, sy, a, i))
    for front in (False, True):
        f = Facets()
        for z, sx, sy, a, i in sorted(shards):
            if (z > 0) != front:
                continue
            hue = [(0.4, 0.95, 1.0), (0.85, 0.5, 1.0), (1.0, 0.5, 0.8)][i % 3]
            sc = 1.0 + 0.35 * z
            crystal(f, sx, sy, a * 0.6 + i, 70 * sc, 26 * sc, hue, alpha=0.9)
        m = f.composite(img, gain=1.2)
        add(img, (0.5, 0.8, 1.0), blur(m, 8) * 0.8)
        if not front:
            oracle(img, cx, cy, 430, t, yaw=0.18 * math.sin(t * 0.7))
    sparkles(img, 21, t, 70, (0, 200, 720, 1100), color=(0.6, 0.9, 1.0), rise=-20)
    img = camera(img, zoom=1.06 - 0.05 * ease(t / SHOT_LEN))
    captions(img, ["THE GLASS ORACLE:", "FIND THE NINTH"], t, y0=1120, color=(0.75, 1.0, 1.0), glow=(0.2, 0.6, 1.0))
    return img


# ---------------------------------------------------------------- 4. THE FIRST LIGHT
def shot_spell(t):
    img = nebula(74, PAL_EMBER, t, pan=(8, -14), gain=1.0)
    stars(img, 14, t, density=0.7)
    cx, cy = 387, 372
    build = min(1.0, 0.35 + t / 2.2)
    m = Pen()
    Sigil(55, points=8, step=3, runes=32, rings=4).draw(m, cx, cy, 300, rot=t * 0.35, width=3.0, progress=build)
    neon(img, m.mask(), (1.0, 0.6, 0.2), core=(1.2, 1.1, 0.9), widths=(3, 11, 34), gains=(0.75, 0.5, 0.32))
    m2 = Pen()
    Sigil(56, points=5, step=2, runes=15).draw(m2, cx, cy, 190, rot=-t * 0.8, width=2.4, progress=build)
    neon(img, m2.mask(), (1.0, 0.3, 0.85))
    god_rays(img, cx, cy, t, (1.0, 0.75, 0.4), seed=4, gain=0.7, reach=600)
    # spiralling motes drawn toward the crystal
    pen = Pen(1)
    for i in range(90):
        a = i * 2.399 + t * (0.8 + (i % 5) * 0.12)
        r = 40 + ((i * 37.0 - t * 90) % 420)
        pen.dot(cx + r * math.cos(a), cy + r * math.sin(a) * 0.9, 1.4 + (i % 3) * 0.7)
    mm = pen.mask()
    add(img, (1.0, 0.85, 0.5), mm * 1.5 + blur(mm, 3) * 1.6)
    oriel = Oriel(300, 1400, 700, rim=(1.0, 0.55, 0.25), rim2=(1.0, 0.3, 0.8), hand=(0.33, 0.9))
    oriel.draw(img, t, staff_ang=-0.35, glow=1.2)
    img = camera(img, zoom=1.0 + 0.06 * ease(t / SHOT_LEN), cx=W / 2 + 20, cy=H / 2 - 40, rot=0.015 * math.sin(t * 0.5))
    captions(img, ["ORIEL CALLS", "THE FIRST LIGHT"], t, y0=1150)
    return img


# ---------------------------------------------------------------- 5. THE STAR SERPENT
def shot_serpent(t):
    horizon = 930
    img = vgradient([(0.0, (0.01, 0.01, 0.06)), (0.5, (0.08, 0.03, 0.2)), (0.72, (0.3, 0.08, 0.35)),
                     (0.727, (0.3, 0.08, 0.35)), (1.0, (0.01, 0.0, 0.04))])
    x, y = coords()
    sky = (y < horizon).astype(np.float32)
    stars(img, 15, t, region=sky)
    # aurora: folded curtains whose hem snakes sideways, with soft vertical rays that fade upward
    rays = blur(fbm(64, W, 91, base=70, octaves=2)[32][None, :].repeat(8, 0), 1.5)[4]
    xs = x[0]
    for k, (base, amp, gain) in enumerate(((600, 60, 1.0), (430, 40, 0.55))):
        hem = (base + amp * np.sin(xs * 0.008 + t * 0.35 + k * 2.1)
               + amp * 0.6 * np.sin(xs * 0.021 - t * 0.6 + k) + amp * 0.25 * np.sin(xs * 0.05 + t * 1.1))
        # fold brightness: curtains catch more light where the hem turns
        fold = 0.55 + 0.45 * np.abs(np.cos(xs * 0.008 + t * 0.35 + k * 2.1))
        above = hem[None, :] - y
        prof = smoothstep(-4.0, 22.0, above) * np.exp(-np.maximum(above, 0) / 140.0)
        streak = 0.6 + 0.4 * np.roll(rays, int(t * 10) + 120 * k)[None, :]
        aur = prof * streak * fold[None, :] * sky * gain
        green = np.exp(-np.maximum(above, 0) / 70.0)
        add(img, (0.15, 1.0, 0.6), aur * green * 0.85)
        add(img, (0.75, 0.25, 1.0), aur * (1 - green) * 0.6)
    # the serpent: rises from the sea, then coils around the moon, behind and in front
    mx, my, mr = 380, 430, 150
    n_rise, n_wrap = 34, 96
    sway = 18 * math.sin(t * 0.9)
    # the coil starts on the near side of the moon (sin(a) < 0.15 is "in front"), so the rise and
    # the first loop share one depth state and are drawn as one unbroken run
    a0, sweep = math.pi * 1.02 + 0.05 * math.sin(t * 0.7), math.pi * 1.9

    def coil(s):
        a = a0 - s * sweep
        rx, ry = 245 - 50 * s, 85 - 20 * s
        return (mx + rx * math.cos(a) + sway * s, my + 60 - s * 190 - ry * math.sin(a)), math.sin(a) < 0.15

    wrap = [coil(i / (n_wrap - 1)) for i in range(n_wrap)]
    # rise: cubic Hermite from the sea to the coil's first point, matching its position and tangent,
    # plus a sideways undulation whose value and slope both vanish at the join
    (p1x, p1y), _ = wrap[0]
    (qx, qy), _ = coil(1e-3)
    tl = math.hypot(qx - p1x, qy - p1y)
    p0x, p0y = 150 + 20 * math.sin(t * 0.8), 1010.0
    span = math.hypot(p1x - p0x, p1y - p0y)
    m0 = (0.0, -span)
    m1 = ((qx - p1x) / tl * span, (qy - p1y) / tl * span)
    path, front = [], []
    for i in range(n_rise):
        s = i / n_rise
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        wig = 45 * math.sin(math.pi * s) ** 2 * math.sin(s * 5.0 + t * 0.8)
        path.append((h00 * p0x + h10 * m0[0] + h01 * p1x + h11 * m1[0] + wig,
                     h00 * p0y + h10 * m0[1] + h01 * p1y + h11 * m1[1]))
        front.append(wrap[0][1])
    for p, f in wrap:
        path.append(p)
        front.append(f)
    # the neck arches over and the head strikes down toward the Wayfarer
    hx, hy = path[-1]
    th = math.atan2(hy - path[-2][1], hx - path[-2][0])   # continue the coil's own heading: no kink
    for j in range(22):
        th += 0.118 + 0.01 * math.sin(t * 1.3)
        hx += 9.0 * math.cos(th)
        hy += 9.0 * math.sin(th)
        path.append((hx, hy))
        front.append(True)
    runs, cur = [], [0]
    for i in range(1, len(path)):
        if front[i] != front[cur[-1]]:
            runs.append(cur)
            cur = [i - 1]
        cur.append(i)
    runs.append(cur)
    N = len(path)

    def draw_run(r, dim):
        serpent(img, [path[j] for j in r], t, width=40, head_scale=1.2, head=(r[-1] == N - 1),
                span=(r[0] / N, (r[-1] + 1) / N), dim=dim)

    for r in runs:
        if not front[r[len(r) // 2]]:
            draw_run(r, 0.55)
    d = np.hypot(x - mx, y - my)
    disk = smoothstep(mr + 1, mr - 1, d)
    crat = fbm(H, W, 92, base=10, octaves=5)
    shade = np.clip(1.15 - ((x - mx + 60) ** 2 + (y - my + 60) ** 2) / (2.2 * mr * mr), 0.25, 1.0)
    moon = (col((1.0, 0.86, 1.05)) * (0.55 + 0.6 * smoothstep(0.3, 0.75, crat))[..., None]
            + col((0.2, 0.5, 0.9)) * (1 - shade)[..., None]) * (0.35 + 0.75 * shade)[..., None]
    add(img, (0.6, 0.45, 1.0), blur(disk, 40) * 0.8)
    over(img, moon, disk)
    for r in runs:
        if front[r[len(r) // 2]]:
            draw_run(r, 1.0)
    # sea: mirrored sky with ripples
    sea = y > horizon
    # ripple amp * freq = 3.5 * 0.2 = 0.7 < 1, so the mirror map stays monotonic (no folded bands)
    src_y = np.clip(2 * horizon - y + 3.5 * np.sin(y * 0.2 + t * 3.0), 0, horizon - 1).astype(int)
    src_x = np.clip(x + 4 * np.sin(y * 0.11 + t * 2.0), 0, W - 1).astype(int)
    refl = img[src_y, src_x] * 0.45
    img[sea] = img[sea] * 0.2 + refl[sea] * col((0.7, 0.8, 1.0))[0, 0]
    # moon glitter: short broken dashes (not continuous sine lines), fading away from the horizon
    rows = np.sin(y * 0.9 + t * 5 + np.sin(x * 0.2) * 2) > 0.8
    dashes = np.sin(x * 0.13 + y * 3.7 + t * 2.0) > 0.35
    glitter = np.exp(-((x - mx) / 55) ** 2) * sea * rows * dashes * np.exp(-(y - horizon) / 260.0)
    add(img, (0.9, 0.9, 1.0), glitter.astype(np.float32) * 0.9)
    add(img, (0.8, 0.5, 1.0), np.exp(-np.abs(y - horizon) / 3.0) * 0.6)
    # Oriel, small on a crystal rock in the sea, watching
    rock = Pen()
    rock.poly([(470, 1005), (500, 965), (545, 950), (600, 958), (640, 990), (660, 1012)])
    rm = rock.mask()
    over(img, (0.03, 0.01, 0.08), rm)
    add(img, (0.6, 0.4, 1.0), np.clip(rm - np.roll(rm, 2, 0), 0, 1) * 1.2)
    rf = Facets()
    crystal(rf, 615, 975, 0.35, 70, 18, (0.4, 0.95, 1.0), 0.9)
    crystal(rf, 495, 985, -0.4, 50, 14, (0.85, 0.5, 1.0), 0.9)
    ra = rf.composite(img, gain=1.1)
    add(img, (0.4, 0.8, 1.0), blur(ra, 6) * 0.6)
    Oriel(560, 955, 150, facing="back", rim=(0.3, 1.0, 0.7), rim2=(0.8, 0.4, 1.0)).draw(img, t, staff_ang=0.15)
    img = camera(img, zoom=1.07 - 0.06 * ease(t / SHOT_LEN), cy=H / 2 + 30)
    captions(img, ["THE STAR SERPENT", "HUNTS THE LIGHT"], t, y0=1110, color=(0.7, 1.0, 0.85), glow=(0.2, 0.9, 0.6))
    return img


# ---------------------------------------------------------------- 6. THE CRYSTAL VALE
def shot_vale(t):
    horizon = 760
    img = vgradient([(0.0, (0.06, 0.01, 0.16)), (0.35, (0.35, 0.08, 0.45)), (0.55, (1.0, 0.45, 0.45)),
                     (0.595, (1.2, 0.8, 0.45)), (0.6, (0.12, 0.03, 0.15)), (1.0, (0.03, 0.0, 0.06))])
    neb = nebula(85, PAL_ORCHID, t, pan=(10, 0), gain=0.7)
    _, y = coords()
    img += neb * np.clip(1 - y / 560, 0, 1)[..., None]
    stars(img, 16, t, region=np.clip(1 - y / 520, 0, 1))
    planet(img, 120, 210, 60, base=(0.3, 0.6, 0.8), band=(0.6, 1.0, 1.0), t=t, ring=False, seed=3)
    # the eight burning sigils (the ninth is dark)
    sigil_chain(img, 360, 370, 250, t, lit=8, squash=0.5, R=40, phase=t * 0.12, dim_idx=8)
    ridge(img, horizon, 44, 60, (0.12, 0.02, 0.18), (1.0, 0.6, 0.5), rough=8)
    floor(img, horizon, top=(0.2, 0.05, 0.25), bottom=(0.03, 0.0, 0.06))
    neon_grid(img, horizon, (1.0, 0.45, 0.8), t, speed=0.3, fade=0.55)
    hues = [(0.35, 0.9, 1.0), (0.7, 0.45, 1.0), (1.0, 0.45, 0.8)]
    rng = np.random.default_rng(6)
    far = Facets()
    for i in range(18):
        bx = rng.uniform(0, W)
        crystal(far, bx, horizon + 4, rng.uniform(-0.4, 0.4), rng.uniform(50, 130), rng.uniform(14, 30), hues[i % 3], 0.75)
    a = far.composite(img, gain=0.9)
    add(img, (0.6, 0.6, 1.0), blur(a, 6) * 0.5)
    # prism beams fanning from the great crystals
    x, yy = coords()
    for (ox, oy, ang) in ((140, 560, -0.6), (585, 520, 0.55)):
        da = np.arctan2(yy - oy, x - ox) - (math.pi / 2 + ang)
        da = (da + math.pi) % math.tau - math.pi
        rr = np.hypot(x - ox, yy - oy)
        spec = [(1.0, 0.2, 0.3), (1.0, 0.8, 0.2), (0.3, 1.0, 0.4), (0.2, 0.6, 1.0), (0.7, 0.3, 1.0)]
        for k, c in enumerate(spec):
            band = np.exp(-((da - (k - 2) * 0.035) / 0.016) ** 2) * np.exp(-rr / 700) * (rr > 20)
            add(img, c, band * (0.55 + 0.15 * math.sin(t * 2 + k)))
    near = Facets()
    crystal(near, 110, 1280, -0.32, 820, 150, hues[0], 0.85)
    crystal(near, 30, 1280, -0.12, 600, 120, hues[1], 0.85)
    crystal(near, 640, 1280, 0.3, 860, 160, hues[2], 0.85)
    crystal(near, 720, 1280, 0.08, 560, 110, hues[0], 0.85)
    a = near.composite(img, gain=1.05)
    add(img, (0.5, 0.7, 1.0), blur(a, 14) * 0.35)
    # over-the-shoulder framing: Oriel large and off-centre in the foreground, looking up at the
    # broken ring, the camera tilted (a different angle from the frontal shots 1, 4 and 8)
    floor_sigil(img, NINE[2], 470, 905, 120, t, (0.4, 0.95, 1.0), squash=0.26, gain=0.8)
    sh = Pen()
    sh.ellipse(230, 1262, 230, 40)
    over(img, (0.0, 0.0, 0.02), blur(sh.mask(), 18) * 0.75)
    oriel = Oriel(215, 1300, 780, facing="back", rim=(1.0, 0.6, 0.5), rim2=(0.4, 0.9, 1.0))
    oriel.draw(img, t, staff_ang=0.22, glow=1.15)
    sparkles(img, 31, t, 80, (0, 300, 720, 1200), color=(1.0, 0.85, 1.0))
    img = camera(img, zoom=1.09 + 0.04 * ease(t / SHOT_LEN), cx=W / 2 - 25, cy=H / 2 + 20,
                 rot=-0.045 + 0.012 * math.sin(t * 0.4))
    captions(img, ["EIGHT SIGILS BURN", "THE NINTH IS LOST"], t, y0=1150)
    return img


# ---------------------------------------------------------------- 7. THE NINTH GATE
def shot_gate(t):
    img = blank((0.01, 0.0, 0.04))
    cx, cy = 360, 560
    x, y = coords()
    ang = np.arctan2(y - cy, x - cx)
    r = np.hypot(x - cx, y - cy) + 1
    # hyperspace streaks flowing outward
    rng = np.random.default_rng(77)
    a = np.zeros_like(ang)
    for _ in range(6):
        a += np.sin(ang * rng.integers(20, 90) + rng.uniform(0, 6.28))
    streak = np.clip(a / 3.0, 0, 1) ** 3
    flow = 0.5 + 0.5 * np.sin(np.log(r) * 9 - t * 7 + ang * 2)
    hue = 0.5 + 0.5 * np.sin(ang * 2 + t * 0.4)
    c1, c2 = col((0.3, 0.85, 1.0)), col((1.0, 0.3, 0.85))
    tunnel = (streak * flow * smoothstep(30, 220, r))[..., None] * (c1 * hue[..., None] + c2 * (1 - hue[..., None]))
    img += tunnel * 1.3
    add(img, (0.85, 0.95, 1.0), np.exp(-r / 70) * 2.2)
    add(img, (0.4, 0.6, 1.0), np.exp(-r / 260) * 0.7)
    # chrome rings rushing toward the camera
    for k in range(6):
        ph = ((t * 0.35 + k / 6) % 1.0)
        rr = 40 * math.exp(ph * 3.4)
        thick = max(2.0, rr * 0.07)
        p = Pen()
        pts = [(cx + rr * math.cos(q), cy + rr * 0.92 * math.sin(q)) for q in np.linspace(0, math.tau, 180)]
        p.line(pts, thick)
        m = p.mask()
        v = np.sin(ang + 0.6) * 0.9
        from .cosmos import chrome_env
        over(img, chrome_env(v) * (0.6 + 0.4 * ph), m * min(1.0, ph * 3))
        add(img, (1.0, 0.4, 0.9) if k % 2 else (0.3, 0.9, 1.0), blur(m, thick * 0.8) * 1.2 * min(1.0, ph * 3))
    floor_sigil(img, NINE[8], 360, 1068, 220, t, (0.4, 0.95, 1.0), squash=0.24, prog=min(1.0, 0.3 + t / 3))
    oriel = Oriel(360, 1066, 440, facing="back", rim=(0.4, 0.9, 1.0), rim2=(1.0, 0.4, 0.9))
    oriel.draw(img, t, staff_ang=-0.08, glow=1.2)
    img = camera(img, zoom=1.0 + 0.08 * ease(t / SHOT_LEN), cy=H / 2 - 30)
    captions(img, ["THE NINTH GATE", "OPENS"], t, y0=1178, size=36, color=(0.8, 1.0, 1.0), glow=(0.3, 0.6, 1.0))
    return img


# ---------------------------------------------------------------- 8. NEXT: THE CRYSTAL KING
def shot_finale(t):
    """Next-episode tease: past the gate, a colossal Crystal King rises at dawn, crowned by the
    nine stolen sigils; Oriel, small and back-lit, faces him with the prism staff raised."""
    horizon = 840
    img = vgradient([(0.0, (0.03, 0.0, 0.1)), (0.3, (0.22, 0.04, 0.32)), (0.5, (0.85, 0.25, 0.45)),
                     (0.64, (1.25, 0.75, 0.4)), (0.657, (0.1, 0.02, 0.12)), (1.0, (0.02, 0.0, 0.05))])
    neb = nebula(47, PAL_DAWN, t, pan=(-5.0, 6.0), gain=0.55)
    _, y = coords()
    img += neb * np.clip(1 - y / 620, 0, 1)[..., None]
    stars(img, 17, t, region=np.clip(1 - y / 480, 0, 1))
    x, _ = coords()
    # the dawn sun breaks behind the King's shoulders
    sun = np.exp(-np.hypot(x - 360, y - 640) / 170)
    add(img, (1.0, 0.7, 0.4), sun * 1.1)
    kx, ky = 360, 455 + 35 * (1 - ease(t / SHOT_LEN))          # he rises through the shot
    god_rays(img, kx, ky, t, (1.0, 0.6, 0.4), seed=12, gain=0.55, reach=800)
    # the nine sigils, lit, now orbit the King's crown
    sigil_chain(img, kx, ky - 40, 285, t, lit=9, R=30, phase=t * 0.12, squash=0.78,
                colors=[(1.0, 0.75, 0.35), (1.0, 0.45, 0.9), (0.4, 0.95, 1.0)])
    crystal_king(img, kx, ky, 112, t)
    floor(img, horizon, top=(0.14, 0.03, 0.16), bottom=(0.02, 0.0, 0.04))
    add(img, (1.0, 0.6, 0.4), np.exp(-np.abs(y - horizon) / 4.0) * 0.8)
    neon_grid(img, horizon, (1.0, 0.55, 0.3), t, speed=0.35, fade=0.7)
    rng = np.random.default_rng(14)
    shards = Facets()
    hues = [(0.4, 0.95, 1.0), (0.85, 0.5, 1.0), (1.0, 0.55, 0.75)]
    for i in range(14):
        bx = rng.uniform(0, W)
        if 250 < bx < 470:
            continue
        crystal(shards, bx, horizon + 3, rng.uniform(-0.35, 0.35), rng.uniform(40, 110), rng.uniform(12, 26), hues[i % 3], 0.8)
    a = shards.composite(img, gain=0.95)
    add(img, (0.6, 0.6, 1.0), blur(a, 5) * 0.5)
    # Oriel: back view, foreground left, still unmistakable (hood, cowl rim, prism staff)
    floor_sigil(img, NINE[8], 245, 1052, 140, t, (0.4, 0.95, 1.0), squash=0.26)
    sh = Pen()
    sh.ellipse(245, 1054, 85, 14)
    over(img, (0.0, 0.0, 0.0), blur(sh.mask(), 6) * 0.6)
    Oriel(245, 1050, 400, facing="back", rim=(1.0, 0.7, 0.4), rim2=(0.4, 0.9, 1.0)).draw(img, t, staff_ang=0.3, glow=1.3)
    sparkles(img, 9, t, 70, (0, 200, 720, 1060), color=(1.0, 0.85, 0.6))
    img = camera(img, zoom=1.0 + 0.06 * ease(t / SHOT_LEN), cy=H / 2 - 10)
    captions(img, ["NEXT EPISODE:", "THE CRYSTAL KING"], t, start=0.4, y0=1160, size=36, gap=12,
             color=(0.7, 0.95, 1.0), glow=(0.2, 0.6, 1.0))
    return img


SHOTS = [shot_wayfarer, shot_pyramid, shot_oracle, shot_spell, shot_serpent, shot_vale, shot_gate, shot_finale]
DURATION = SHOT_LEN * len(SHOTS)


def frame_at(tg: float) -> np.ndarray:
    """Global timeline with short cross-dissolves at shot boundaries."""
    i = min(int(tg // SHOT_LEN), len(SHOTS) - 1)
    tl = tg - i * SHOT_LEN
    img = SHOTS[i](tl)
    if i + 1 < len(SHOTS) and tl > SHOT_LEN - XFADE:
        k = ease((tl - (SHOT_LEN - XFADE)) / XFADE)
        nxt = SHOTS[i + 1](max(0.0, tl - SHOT_LEN))   # shots are only defined for t >= 0
        img = img * (1 - k) + nxt * k
    return img

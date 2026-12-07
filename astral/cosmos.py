"""Cosmos: airbrushed nebulae (domain-warped fBm), twinkling starfields, chrome sky env, planets."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .core import H, W, Pen, add, blur, coords, col, resize, smoothstep

NEB_W, NEB_H = 520, 900   # nebula texture size (half-res space, with pan margin)


def value_noise(h, w, cells_y, rng):
    cells_x = max(2, int(round(cells_y * w / h)))
    g = rng.random((cells_y + 3, cells_x + 3)).astype(np.float32)
    im = Image.fromarray(g, "F").resize((w + int(w * 3 / cells_x), h + int(h * 3 / cells_y)), Image.BICUBIC)
    a = np.asarray(im)
    oy, ox = int(h * 1.5 / cells_y), int(w * 1.5 / cells_x)
    return a[oy:oy + h, ox:ox + w]


def fbm(h, w, seed, base=3, octaves=6, gain=0.55):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        out += value_noise(h, w, base * 2 ** o, rng) * amp
        tot += amp
        amp *= gain
    return out / tot


def warped(h, w, seed, base=3, strength=60.0):
    wx = fbm(h, w, seed + 1, base=2, octaves=4) - 0.5
    wy = fbm(h, w, seed + 2, base=2, octaves=4) - 0.5
    f = fbm(h, w, seed, base=base, octaves=7)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return ndi.map_coordinates(f, [yy + wy * strength, xx + wx * strength], order=1, mode="reflect")


@lru_cache(maxsize=8)
def nebula_texture(seed: int, palette: tuple):
    """Return an RGB HDR texture of a nebula. palette = (deep, mid, hot, accent) colours."""
    deep, mid, hot, accent = (np.asarray(c, np.float32) for c in palette)
    d1 = warped(NEB_H, NEB_W, seed, base=3, strength=90)
    d2 = warped(NEB_H, NEB_W, seed + 17, base=4, strength=70)
    dust = warped(NEB_H, NEB_W, seed + 33, base=5, strength=50)
    a = smoothstep(0.42, 0.78, d1)
    b = smoothstep(0.5, 0.82, d2)
    core = smoothstep(0.62, 0.9, d1) * smoothstep(0.45, 0.8, d2)
    lanes = smoothstep(0.55, 0.75, dust)
    tex = deep[None, None] * (0.55 + 0.6 * d1[..., None])
    tex = tex + mid[None, None] * (a ** 1.4)[..., None] * 1.15
    tex = tex + accent[None, None] * (b ** 1.6)[..., None] * 0.95
    tex = tex + hot[None, None] * (core ** 1.2)[..., None] * 1.6
    tex *= (1.0 - 0.62 * lanes)[..., None]
    return tex.astype(np.float32)


def nebula(seed, palette, t, pan=(0.0, -18.0), zoom0=1.0, zoom_rate=0.012, gain=1.0):
    """Sample the nebula with a slow drift and push-in; returns full-res RGB."""
    tex = nebula_texture(seed, tuple(tuple(c) for c in palette))
    oh, ow = H // 2, W // 2
    z = zoom0 + zoom_rate * t
    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    sx = NEB_W / 2 + (xx - ow / 2) / z + pan[0] * t
    sy = NEB_H / 2 + (yy - oh / 2) / z + pan[1] * t
    out = np.stack([ndi.map_coordinates(tex[..., c], [sy, sx], order=1, mode="mirror") for c in range(3)], -1)
    return resize(out, W, H) * gain


# ---------------------------------------------------------------- stars
@lru_cache(maxsize=16)
def star_catalog(seed, n=1400):
    rng = np.random.default_rng(seed)
    x = rng.random(n) * W
    y = rng.random(n) * H
    b = rng.pareto(2.2, n).astype(np.float32) * 0.35 + 0.15
    ph = rng.random(n) * 6.283
    hue = rng.random(n)
    return x, y, np.minimum(b, 6.0), ph, hue


def stars(img, seed, t, region=None, density=1.0, drift=(0.0, 0.0), flares=8):
    x, y, b, ph, hue = star_catalog(seed)
    n = int(len(x) * min(density, 1.0))
    x = (x[:n] + drift[0] * t) % W
    y = (y[:n] + drift[1] * t) % H
    tw = b[:n] * (0.75 + 0.25 * np.sin(ph[:n] + t * 3.1))
    field = np.zeros((H, W), np.float32)
    np.add.at(field, (y.astype(int), x.astype(int)), tw)
    if region is not None:
        field *= region
    cool = col((0.75, 0.85, 1.0))
    sharp = ndi.gaussian_filter(field, 0.7) * 3.0
    soft = blur(field, 3.0) * 6.0
    add(img, cool, sharp + soft)
    # a few big flare stars with four-point spikes
    idx = np.argsort(-b[:n])[:flares]
    pen = Pen(1)
    for i in idx:
        cx, cy, L = x[i], y[i], 10 + 22 * min(b[i], 3) / 3 * (0.8 + 0.2 * math.sin(ph[i] + t * 2))
        if region is not None and region[int(cy) % H, int(cx) % W] < 0.2:
            continue
        pen.line([(cx - L, cy), (cx + L, cy)], 1.2, fill=200)
        pen.line([(cx, cy - L), (cx, cy + L)], 1.2, fill=200)
        pen.dot(cx, cy, 2.2)
    m = pen.mask()
    add(img, (0.9, 0.9, 1.0), m * 1.4 + blur(m, 4) * 1.2)
    return img


# ---------------------------------------------------------------- chrome environment
ENV_V = np.array([-1.0, -0.45, -0.12, -0.015, 0.0, 0.04, 0.25, 0.6, 1.0], np.float32)
ENV_C = np.array([
    (1.00, 0.62, 0.25),   # warm ground glow
    (0.55, 0.18, 0.30),
    (0.10, 0.03, 0.12),   # dark band below the horizon
    (0.25, 0.08, 0.30),
    (1.35, 1.25, 1.35),   # horizon flash
    (1.00, 0.78, 1.05),
    (0.55, 0.60, 1.05),
    (0.18, 0.30, 0.85),
    (0.05, 0.08, 0.32),
], np.float32)


def chrome_env(v):
    """80s chrome reflection: v in [-1, 1] is the reflected ray's up component."""
    v = np.clip(v, -1, 1)
    return np.stack([np.interp(v, ENV_V, ENV_C[:, c]) for c in range(3)], -1).astype(np.float32)


def chrome_sphere(img, cx, cy, r, tint=(1, 1, 1), light=(-0.5, -0.6)):
    x, y = coords()
    nx = (x - cx) / r
    ny = (y - cy) / r
    d2 = nx * nx + ny * ny
    inside = d2 < 1.0
    m = np.clip((1.0 - np.sqrt(np.minimum(d2, 4.0))) * r, 0, 1)
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    ry = 2 * nz * (-ny)
    c = chrome_env(ry * 0.9 + 0.08) * col(tint)
    spec = np.clip(nx * light[0] + ny * light[1] + nz * 0.6, 0, 1) ** 40 * 2.5
    fres = (1 - nz) ** 3
    c = c * (1 - 0.5 * fres[..., None]) + spec[..., None]
    img[inside] = img[inside] * (1 - m[inside, None]) + c[inside] * m[inside, None]
    return img


# ---------------------------------------------------------------- planet
@lru_cache(maxsize=4)
def _bands(seed):
    rng = np.random.default_rng(seed)
    return fbm(256, 64, seed, base=6, octaves=4), rng.random()


def planet(img, cx, cy, r, base, band, t, ring=True, seed=5, light=(-0.6, -0.5), ring_tilt=0.28,
           ring_col=(1.0, 0.75, 0.95)):
    x, y = coords()
    nx, ny = (x - cx) / r, (y - cy) / r
    d2 = nx * nx + ny * ny
    inside = d2 < 1
    edge = np.clip((1 - np.sqrt(np.minimum(d2, 4))) * r, 0, 1)
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    lam = np.clip(nx * light[0] + ny * light[1] + nz * 0.55, 0, 1)
    bands, _ = _bands(seed)
    lat = np.clip((ny + 1) * 0.5 * 255, 0, 255).astype(int)
    lon = (((np.arctan2(nx, nz + 1e-3) / 3.1416 + 1) * 32 + t * 2) % 64).astype(int)
    bb = bands[lat, lon]
    surf = col(base) * (0.6 + 0.6 * bb[..., None]) + col(band) * smoothstep(0.55, 0.7, bb)[..., None] * 0.8
    shade = surf * (0.1 + 1.1 * lam[..., None] ** 0.9)
    rim = (1 - nz) ** 2.5 * 1.3
    shade = shade + col(band) * rim[..., None] * 0.7
    if ring:
        # back half of the ring first (behind the planet)
        _ring(img, cx, cy, r, ring_tilt, ring_col, front=False)
    img[inside] = img[inside] * (1 - edge[inside, None]) + shade[inside] * edge[inside, None]
    if ring:
        _ring(img, cx, cy, r, ring_tilt, ring_col, front=True)
    halo = blur(inside.astype(np.float32), r * 0.12)
    add(img, band, np.clip(halo - inside, 0, 1) * 0.9)
    return img


def _ring(img, cx, cy, r, tilt, color, front):
    x, y = coords()
    dx, dy = (x - cx), (y - cy)
    a, b = math.cos(tilt), math.sin(tilt)
    u = dx * a + dy * b
    v = (-dx * b + dy * a) / 0.2
    rr = np.sqrt(u * u + v * v) / r
    band = smoothstep(1.35, 1.42, rr) * (1 - smoothstep(1.95, 2.05, rr))
    stripes = 0.6 + 0.4 * np.sin(rr * 60)
    sel = (v > 0) if front else (v <= 0)
    m = band * stripes * sel
    if not front:
        inside = (dx * dx + dy * dy) < r * r
        m = m * (~inside)
    add(img, color, m * 0.8)

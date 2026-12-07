"""Astral Age canvas core: float RGB frames, supersampled vector masks, glow and bloom.

Every picture in the pilot is built here from numbers: no images are loaded from disk.
Frames are float32 arrays (H, W, 3) in display space, values may exceed 1.0 (HDR) until
`finish()` folds them back with a soft shoulder.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

W, H = 720, 1280          # render size; ffmpeg upsamples to 1080x1920 for delivery
FPS = 24
SS = 2                    # supersampling factor for vector masks


def blank(color=(0.0, 0.0, 0.0)) -> np.ndarray:
    f = np.empty((H, W, 3), np.float32)
    f[:] = color
    return f


@lru_cache(maxsize=1)
def coords():
    """Pixel-centre coordinate grids (x, y) in render pixels."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    return x + 0.5, y + 0.5


def col(c) -> np.ndarray:
    return np.asarray(c, np.float32).reshape(1, 1, 3)


# ---------------------------------------------------------------- vector masks
class Pen:
    """Draws on a supersampled 'L' canvas in render-pixel units."""

    def __init__(self, ss: int = SS):
        self.ss = ss
        self.im = Image.new("L", (W * ss, H * ss), 0)
        self.d = ImageDraw.Draw(self.im)

    def _p(self, pts):
        s = self.ss
        return [(float(x) * s, float(y) * s) for x, y in pts]

    def poly(self, pts, fill=255):
        if len(pts) >= 3:
            self.d.polygon(self._p(pts), fill=fill)

    def line(self, pts, width, fill=255, round_caps=True):
        p = self._p(pts)
        w = max(1, int(round(width * self.ss)))
        if len(p) >= 2:
            self.d.line(p, fill=fill, width=w, joint="curve")
        if round_caps:
            r = w / 2.0
            for (x, y) in (p[0], p[-1]):
                self.d.ellipse((x - r, y - r, x + r, y + r), fill=fill)

    def dot(self, x, y, r, fill=255):
        s = self.ss
        self.d.ellipse(((x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s), fill=fill)

    def ellipse(self, cx, cy, rx, ry, fill=255):
        s = self.ss
        self.d.ellipse(((cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s), fill=fill)

    def mask(self) -> np.ndarray:
        small = self.im.resize((W, H), Image.BOX)
        return np.asarray(small, np.float32) / 255.0


# ---------------------------------------------------------------- resampling & blur
def resize2d(a: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((w, h), Image.BILINEAR))


def resize(a: np.ndarray, w: int, h: int) -> np.ndarray:
    if a.ndim == 2:
        return resize2d(a, w, h)
    return np.stack([resize2d(a[..., c], w, h) for c in range(a.shape[2])], axis=-1)


def downsample(a: np.ndarray, f: int) -> np.ndarray:
    h, w = a.shape[:2]
    if a.ndim == 2:
        return a.reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    return a.reshape(h // f, f, w // f, f, a.shape[2]).mean(axis=(1, 3))


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur; large radii run on a downsampled copy."""
    if sigma <= 0:
        return a
    h, w = a.shape[:2]
    f = 1
    for cand in (16, 8, 4, 2):
        if sigma / cand >= 1.5 and h % cand == 0 and w % cand == 0:
            f = cand
            break
    small = downsample(a, f) if f > 1 else a
    sig = (sigma / f, sigma / f) + ((0,) if a.ndim == 3 else ())
    small = ndi.gaussian_filter(small, sig, mode="nearest")
    return resize(small, w, h) if f > 1 else small


# ---------------------------------------------------------------- compositing
def over(img, color, alpha):
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    c = color if isinstance(color, np.ndarray) and color.ndim == 3 else col(color)
    img *= (1.0 - a)
    img += c * a
    return img


def add(img, color, alpha):
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    c = color if isinstance(color, np.ndarray) and color.ndim == 3 else col(color)
    img += c * a
    return img


def neon(img, m, color, core=(1.0, 1.0, 1.0), widths=(2.0, 7.0, 22.0), gains=(0.6, 0.45, 0.3)):
    """Additive neon: a hot core plus coloured halos at several radii."""
    add(img, np.asarray(core, np.float32) * 0.35 + np.asarray(color, np.float32) * 0.65, m)
    for wdt, g in zip(widths, gains):
        add(img, color, blur(m, wdt) * g)
    return img


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def vgradient(stops):
    """Vertical gradient over the frame. stops: [(y_frac, (r,g,b)), ...]."""
    ys = np.array([s[0] for s in stops], np.float32) * H
    yy = np.arange(H, dtype=np.float32) + 0.5
    cols = np.stack([np.interp(yy, ys, [s[1][c] for s in stops]) for c in range(3)], -1)
    return np.broadcast_to(cols[:, None, :], (H, W, 3)).astype(np.float32).copy()


# ---------------------------------------------------------------- camera & finish
def camera(img, zoom=1.0, cx=W / 2, cy=H / 2, rot=0.0):
    """Crop-and-scale camera move (zoom >= 1) around (cx, cy), optional roll in radians."""
    if zoom <= 1.0001 and abs(rot) < 1e-5:
        return img
    x, y = coords()
    ca, sa = math.cos(rot), math.sin(rot)
    dx, dy = (x - W / 2) / zoom, (y - H / 2) / zoom
    sx = cx + ca * dx - sa * dy
    sy = cy + sa * dx + ca * dy
    out = np.empty_like(img)
    for c in range(3):
        out[..., c] = ndi.map_coordinates(img[..., c], [sy - 0.5, sx - 0.5], order=1, mode="nearest")
    return out


def bloom(img, threshold=0.75, strength=0.9):
    lum = img.max(axis=2, keepdims=True)
    hot = img * np.clip((lum - threshold) / (1.0 - threshold + 1e-6), 0, 4)
    small = downsample(hot, 4)
    b1 = ndi.gaussian_filter(small, (2.0, 2.0, 0))
    b2 = ndi.gaussian_filter(downsample(small, 2), (6.0, 6.0, 0))
    glow = resize(b1, W, H) * 0.6 + resize(b2, W, H) * 0.8
    return img + glow * strength


@lru_cache(maxsize=1)
def _vignette():
    x, y = coords()
    d = ((x - W / 2) / (W * 0.62)) ** 2 + ((y - H / 2) / (H * 0.62)) ** 2
    return (1.0 - 0.38 * np.clip(d, 0, 1.6) ** 1.4).astype(np.float32)[..., None]


def tonemap(img, k=0.72):
    """Hue-preserving soft shoulder: compress the brightest channel, scale the others with it,
    then let only real overloads bleed toward white (keeps neon saturated instead of washed out)."""
    m = np.maximum(img.max(axis=2, keepdims=True), 1e-6)
    over_k = np.maximum(m - k, 0.0)
    m2 = np.where(m > k, k + (1 - k) * (1 - np.exp(-over_k / (1 - k))), m)
    out = img * (m2 / m)
    spill = np.clip((m - 1.6) / 4.0, 0, 0.6)
    return out * (1 - spill) + m2 * spill


def finish(img, frame_index: int, grain=0.016):
    img = bloom(img, threshold=0.85, strength=0.45)
    img *= _vignette()
    img = tonemap(img)
    rng = np.random.default_rng(frame_index * 7919 + 13)
    g = rng.standard_normal((H // 2, W // 2)).astype(np.float32)
    g = np.repeat(np.repeat(g, 2, 0), 2, 1)
    img = img + g[..., None] * grain
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)

"""Score: an original 80s New Age synth cue, synthesized sample by sample (no samples, no loops).

Layers: detuned saw pad through a gentle low-pass, FM glass-bell arpeggio, sub bass, airy noise
choir, a shimmer whoosh at every cut, all through a stereo FFT convolution reverb.
"""
from __future__ import annotations

import wave

import numpy as np

SR = 44100
BPM = 80.0
BEAT = 60.0 / BPM


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12.0)


# one chord per 6-second shot (D dorian / Bb lydian colours)
CHORDS = [
    [50, 57, 60, 64, 65],   # Dm9
    [46, 53, 57, 62, 69],   # Bbmaj7(add13)
    [43, 50, 58, 62, 69],   # Gm9
    [45, 52, 57, 62, 64],   # Asus4 -> colour
    [41, 48, 57, 60, 64],   # Fmaj7
    [48, 55, 62, 64, 67],   # Cadd9
    [46, 53, 60, 62, 65],   # Bb6/9
    [50, 57, 62, 64, 69],   # Dsus2
]


def saw(freq, t, harmonics=18):
    out = np.zeros_like(t)
    for k in range(1, harmonics + 1):
        if freq * k > SR / 2.2:
            break
        out += np.sin(2 * np.pi * freq * k * t) / k
    return out


def onepole_lp(x, cutoff):
    a = np.exp(-2 * np.pi * cutoff / SR)
    from scipy.signal import lfilter
    return lfilter([1 - a], [1, -a], x)


def env_adsr(n, a, r):
    e = np.ones(n)
    na, nr = int(a * SR), int(r * SR)
    e[:na] = np.linspace(0, 1, na)
    e[-nr:] *= np.linspace(1, 0, nr)
    return e


def bell(freq, dur, ratio=3.5, index=2.2):
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = np.exp(-t * 3.2)
    mod = np.sin(2 * np.pi * freq * ratio * t) * index * np.exp(-t * 5)
    return np.sin(2 * np.pi * freq * t + mod) * env


def reverb(x, seconds=3.2, seed=1):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = []
    for ch in range(2):
        ir = rng.standard_normal(n) * np.exp(-t * 6.9 / seconds)
        ir = onepole_lp(ir, 5000)
        ir /= np.sqrt(np.sum(ir ** 2))
        size = 1 << int(np.ceil(np.log2(len(x) + n)))
        y = np.fft.irfft(np.fft.rfft(x[:, ch], size) * np.fft.rfft(ir, size), size)[:len(x)]
        out.append(y)
    return np.stack(out, 1)


def compose(duration, shot_len):
    n = int(duration * SR)
    t = np.arange(n) / SR
    mix = np.zeros((n, 2))
    rng = np.random.default_rng(7)
    for i, chord in enumerate(CHORDS):
        s0 = int(i * shot_len * SR)
        s1 = min(n, int((i + 1) * shot_len * SR + 0.8 * SR))
        seg = np.arange(s1 - s0) / SR
        env = env_adsr(s1 - s0, 0.9, 1.2)
        # pad: three detuned saws per note, panned
        for j, note in enumerate(chord[1:]):
            for det, pan in ((-0.08, 0.2), (0.0, 0.5), (0.09, 0.8)):
                f = midi(note + det)
                v = saw(f, seg + rng.random(), harmonics=14) * env * 0.035
                mix[s0:s1, 0] += v * (1 - pan)
                mix[s0:s1, 1] += v * pan
        # sub bass
        b = np.sin(2 * np.pi * midi(chord[0] - 12) * seg) * env * 0.16
        mix[s0:s1] += b[:, None]
        # arpeggio: sixteenth-note glass bells cycling the chord upward
        step = BEAT / 4
        notes = chord[1:] + [chord[2] + 12, chord[3] + 12]
        k = 0
        while k * step < shot_len:
            on = s0 + int(k * step * SR)
            note = notes[(k * 3) % len(notes)] + 12
            b = bell(midi(note), 1.4) * (0.06 if k % 4 else 0.09)
            e = min(n, on + len(b))
            pan = 0.5 + 0.35 * np.sin(k * 0.7)
            mix[on:e, 0] += b[:e - on] * (1 - pan)
            mix[on:e, 1] += b[:e - on] * pan
            k += 1
        # shimmer whoosh into each cut
        if i > 0:
            w0 = max(0, s0 - int(1.2 * SR))
            wl = s0 + int(0.6 * SR) - w0
            noise = rng.standard_normal((wl, 2))
            sw = np.concatenate([np.linspace(0, 1, s0 - w0) ** 3, np.exp(-np.arange(wl - (s0 - w0)) / (0.15 * SR))])
            nf = onepole_lp(noise[:, 0], 3000)[:, None] * np.ones((1, 2))
            mix[w0:w0 + wl] += nf * sw[:, None] * 0.25
            # deep boom on the downbeat
            bl = int(1.5 * SR)
            bt = np.arange(bl) / SR
            boom = np.sin(2 * np.pi * (55 * np.exp(-bt * 2.5) + 30) * bt) * np.exp(-bt * 3.0) * 0.35
            e = min(n, s0 + bl)
            mix[s0:e] += boom[:e - s0, None]
    # airy choir: band-limited noise following the top note
    air = onepole_lp(rng.standard_normal(n), 1800) - onepole_lp(rng.standard_normal(n), 300)
    mix += (air * 0.05)[:, None] * (0.6 + 0.4 * np.sin(2 * np.pi * t / 12))[:, None]
    wet = reverb(mix)
    out = mix * 0.6 + wet * 0.75
    fade = np.ones(n)
    fi, fo = int(0.05 * SR), int(1.5 * SR)
    fade[:fi] = np.linspace(0, 1, fi)
    fade[-fo:] = np.linspace(1, 0, fo)
    out *= fade[:, None]
    out /= np.max(np.abs(out)) + 1e-9
    return out * 0.89


def write_wav(path, data):
    pcm = (np.clip(data, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())

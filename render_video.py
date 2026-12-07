#!/usr/bin/env python3
"""Render ASTRAL AGE - Episode I "The Ninth Sigil": video.mp4 + keyframes.jpg, fully offline.

  python3 render_video.py            # full render: frames -> ffmpeg (H.264 1080x1920) + synth score
  python3 render_video.py --preview  # render only the 8 sheet sample times to build/preview.png

Frames are drawn procedurally (astral/*), the score is synthesized (astral/score.py) and
ffmpeg encodes them. keyframes.jpg is then cut with exactly the commands RULES.txt gives.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from astral import core  # noqa: E402
from astral.shots import DURATION, SHOT_LEN, frame_at  # noqa: E402

BUILD = os.path.join(ROOT, "build")


def render(i: int) -> bytes:
    return core.finish(frame_at(i / core.FPS), i).tobytes()


def preview(workers: int):
    from PIL import Image
    os.makedirs(BUILD, exist_ok=True)
    times = [(i + 0.5) * DURATION / 8 for i in range(8)]
    idx = [int(round(tt * core.FPS)) for tt in times]
    with Pool(workers) as p:
        frames = p.map(render, idx)
    sheet = Image.new("RGB", (4 * 248 + 3 * 4, 2 * 441 + 4), (0, 0, 0))
    for k, buf in enumerate(frames):
        im = Image.frombytes("RGB", (core.W, core.H), buf)
        im.save(os.path.join(BUILD, f"frame-{k}.png"))
        im = im.resize((248, 441), Image.LANCZOS)
        sheet.paste(im, ((k % 4) * 252, (k // 4) * 445))
    sheet.save(os.path.join(BUILD, "preview.png"))
    print(os.path.join(BUILD, "preview.png"))


def full(workers: int):
    from astral.score import compose, write_wav
    os.makedirs(BUILD, exist_ok=True)
    wav = os.path.join(BUILD, "score.wav")
    t0 = time.time()
    write_wav(wav, compose(DURATION, SHOT_LEN))
    print(f"score: {time.time() - t0:.1f}s", flush=True)
    n = int(round(DURATION * core.FPS))
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{core.W}x{core.H}", "-r", str(core.FPS), "-i", "-",
           "-i", wav,
           "-vf", "scale=1080:1920:flags=lanczos",
           "-c:v", "libx264", "-preset", "slow", "-crf", "19", "-maxrate", "14M", "-bufsize", "28M",
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart",
           "-c:a", "aac", "-b:a", "192k", "-shortest",
           os.path.join(ROOT, "video.mp4")]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    # render in bounded batches: an unbounded imap lets finished frames pile up in RAM
    # whenever the encoder runs slower than the renderers
    batch = workers * 4
    with Pool(workers, maxtasksperchild=64) as p:
        for b0 in range(0, n, batch):
            for buf in p.map(render, range(b0, min(n, b0 + batch))):
                enc.stdin.write(buf)
            if b0 % 96 == 0:
                print(f"frame {b0}/{n}  {time.time() - t0:.0f}s", flush=True)
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("ffmpeg failed")
    subprocess.run(["bash", os.path.join(ROOT, "make_sheet.sh")], cwd=ROOT, check=True)
    print(os.path.join(ROOT, "video.mp4"))


X264 = ["-c:v", "libx264", "-preset", "slow", "-crf", "19", "-maxrate", "14M", "-bufsize", "28M",
        "-pix_fmt", "yuv420p", "-profile:v", "high"]


def segment(k: int, workers: int, half=None):
    """Encode shot k (or one half of it) to build/seg-k[-h].mp4; a finished segment is skipped."""
    os.makedirs(BUILD, exist_ok=True)
    out = os.path.join(BUILD, f"seg-{k}.mp4" if half is None else f"seg-{k}-{half}.mp4")
    if os.path.exists(out):
        print(f"segment {k}: already done")
        return
    per = int(round(SHOT_LEN * core.FPS))
    f0, f1 = k * per, (k + 1) * per
    if half is not None:
        f0, f1 = f0 + half * per // 2, f0 + (half + 1) * per // 2
    tmp = out + ".part.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{core.W}x{core.H}",
           "-r", str(core.FPS), "-i", "-", "-vf", "scale=1080:1920:flags=lanczos"] + X264 + [tmp]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    batch = workers * 4
    with Pool(workers, maxtasksperchild=64) as p:
        for b0 in range(f0, f1, batch):
            for buf in p.map(render, range(b0, min(f1, b0 + batch))):
                enc.stdin.write(buf)
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("ffmpeg failed")
    os.replace(tmp, out)
    print(f"segment {k}: {time.time() - t0:.0f}s")


def assemble():
    """Join the eight segments, re-encode under a 10 Mbit/s cap (file stays far below 100 MiB), mux the synthesized score, cut the sheet."""
    from astral.score import compose, write_wav
    from astral.shots import SHOTS
    wav = os.path.join(BUILD, "score.wav")
    if not os.path.exists(wav):
        write_wav(wav, compose(DURATION, SHOT_LEN))
    lst = os.path.join(BUILD, "segments.txt")
    with open(lst, "w") as f:
        for k in range(len(SHOTS)):
            if os.path.exists(os.path.join(BUILD, f"seg-{k}.mp4")):
                f.write(f"file 'seg-{k}.mp4'\n")
            else:
                f.write(f"file 'seg-{k}-0.mp4'\nfile 'seg-{k}-1.mp4'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-i", wav,
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
                    "-maxrate", "10M", "-bufsize", "20M", "-pix_fmt", "yuv420p", "-profile:v", "high",
                    "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart", os.path.join(ROOT, "video.mp4")], check=True)
    subprocess.run(["bash", os.path.join(ROOT, "make_sheet.sh")], cwd=ROOT, check=True)
    print(os.path.join(ROOT, "video.mp4"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--segment", type=int, help="render one shot to build/seg-K.mp4")
    ap.add_argument("--half", type=int, choices=(0, 1), help="with --segment: render only this half")
    ap.add_argument("--assemble", action="store_true", help="join segments + score into video.mp4")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    if a.preview:
        preview(a.workers)
    elif a.segment is not None:
        segment(a.segment, a.workers, a.half)
    elif a.assemble:
        assemble()
    else:
        full(a.workers)

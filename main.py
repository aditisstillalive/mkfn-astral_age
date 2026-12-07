"""ASTRAL AGE - Episode I "The Ninth Sigil": make.fun entry program.

The pilot video (video.mp4) is rendered offline by render_video.py from procedural frames and a
synthesized score; keyframes.jpg is its 8-still sheet, cut with the bounty's exact ffmpeg commands.
This program (Python 3.13, standard library only) hands that sheet to the judge: it copies
keyframes.jpg to $MAKEFUN_OUTPUT_DIR/entry.png (default /output) and prints the path.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHEET = os.path.join(HERE, "keyframes.jpg")


def main() -> int:
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(SHEET, out)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""ASTRAL AGE - Episode I "The Ninth Sigil": make.fun entry program.

The pilot video (video.mp4, 48 s, 1080x1920, H.264 + AAC) is rendered offline by render_video.py
from procedural frames and a synthesized score; keyframes.jpg is its 8-still sheet, cut with the
bounty's exact ffmpeg commands (make_sheet.sh). This program (Python 3.13, standard library only)
hands that sheet to the judge: it checks the sheet against the gate's caps, copies it to
$MAKEFUN_OUTPUT_DIR/entry.png (default /output) and prints the path.
"""
import os
import shutil
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHEET = os.path.join(HERE, "keyframes.jpg")
MAX_BYTES = 1_048_576        # gate: at most 1 MiB
MAX_SIDE = 1024              # gate: at most 1024 x 1024 pixels
SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def image_size(data: bytes):
    """(kind, width, height) of a JPEG or PNG, read from its headers."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        return "png", w, h
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 4 <= len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7 or marker == 0xFF:
                i += 1 if marker == 0xFF else 2
                continue
            seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
            if marker in SOF_MARKERS:
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return "jpeg", w, h
            i += 2 + seg_len
        raise ValueError("JPEG without a frame header")
    raise ValueError("sheet is neither JPEG nor PNG")


def check_sheet(path: str):
    with open(path, "rb") as f:
        data = f.read()
    kind, w, h = image_size(data)
    if len(data) > MAX_BYTES:
        raise ValueError(f"sheet is {len(data)} bytes, over the {MAX_BYTES}-byte cap")
    if w > MAX_SIDE or h > MAX_SIDE:
        raise ValueError(f"sheet is {w}x{h}, over {MAX_SIDE}x{MAX_SIDE}")
    if kind == "jpeg" and not data.rstrip(b"\x00").endswith(b"\xff\xd9"):
        raise ValueError("sheet JPEG is truncated (no end-of-image marker)")
    return kind, w, h, len(data)


def main() -> int:
    try:
        kind, w, h, size = check_sheet(SHEET)
    except (OSError, ValueError, struct.error) as e:
        print(f"keyframes.jpg failed the gate check: {e}", file=sys.stderr)
        return 1
    # MAKEFUN_OUTPUT_DIR if the harness sets it (and it is non-empty), otherwise /output
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(SHEET, out)
    print(f"sheet: {kind} {w}x{h}, {size} bytes", file=sys.stderr)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

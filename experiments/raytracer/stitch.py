#!/usr/bin/env python3
"""Stitch vertically rendered PPM bands (in order) into one image.

    python3 stitch.py band0.ppm band1.ppm band2.ppm band3.ppm street.ppm

All bands must share width and maxval; heights sum to the final height.
"""

from __future__ import annotations

import sys


def read_ppm(path: str) -> tuple[int, int, int, bytes]:
    """Width, height, maximum value and pixels of a binary PPM (P6) file."""
    with open(path, "rb") as fh:
        magic = fh.readline().strip()
        if magic != b"P6":
            raise ValueError(f"{path}: not a P6 PPM")
        while True:  # skip comment lines
            line = fh.readline()
            if not line.startswith(b"#"):
                break
        width, height = (int(x) for x in line.split())
        maxval = int(fh.readline().strip())
        return width, height, maxval, fh.read()


def main(argv: list[str]) -> int:
    """Write the bands below each other into the last file named."""
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    *bands, out = argv
    parsed = [read_ppm(p) for p in bands]
    width, _, maxval = parsed[0][0], parsed[0][1], parsed[0][2]
    if any(w != width or m != maxval for w, _, m, _ in parsed):
        raise ValueError("all bands must share width and maxval")
    height = sum(h for _, h, _, _ in parsed)
    with open(out, "wb") as fh:
        fh.write(f"P6\n{width} {height}\n{maxval}\n".encode())
        for _, _, _, pixels in parsed:
            fh.write(pixels)
    print(f"wrote {out} ({width}x{height} from {len(bands)} bands)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

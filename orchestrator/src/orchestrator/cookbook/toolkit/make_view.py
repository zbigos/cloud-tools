#!/usr/bin/env python3
"""Secondary double-check view of an image (PIL only).

Usage:
    python3 -I make_view.py <in.jpg> --kind binarize|invert|contrast \
        --out <out.jpg>

This is a double-check only: the grayscale crop is always the primary
evidence. Thresholding can erase faint diacritic dots, and stray ink
blots mimic diacritics in binarized views -- never settle a word on a
binarized view alone.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageOps


def binarize(gray: Image.Image, threshold: int = 180) -> Image.Image:
    """Black and white only. Loses faint strokes."""
    return gray.point(lambda p: 255 if p > threshold else 0)


def contrast_stretch(gray_img: Image.Image, lo_pct: float = 1.0,
                     hi_pct: float = 99.0) -> Image.Image:
    """Spread the grey levels between two percentiles over the full range."""
    arr = np.asarray(gray_img, dtype=np.float32)
    lo, hi = np.percentile(arr, [lo_pct, hi_pct])
    if hi <= lo:
        return gray_img
    return Image.fromarray(
        np.clip((arr - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8),
        mode="L")


def main() -> None:
    """Write one view of one image."""
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--kind", required=True,
                    choices=("binarize", "invert", "contrast"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with Image.open(args.source) as im:
        gray = ImageOps.exif_transpose(im).convert("L")
        if args.kind == "binarize":
            out = binarize(gray)
        elif args.kind == "invert":
            out = ImageOps.invert(gray)
        else:
            out = contrast_stretch(gray)
    parent = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(parent, exist_ok=True)
    out.convert("RGB").save(args.out, quality=95)
    print(f"wrote {args.out} ({args.kind} of {args.source})")


if __name__ == "__main__":
    main()

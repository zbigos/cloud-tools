"""Pixel work for prep.py: loading, contrast and the position strip."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps

# Contrast stretching never spreads fewer grey levels than this over the full
# range. On a page with hardly any ink it would turn paper noise into ink.
MIN_LEVELS = 64


def load_gray(path: str, width: int) -> npt.NDArray[np.uint8]:
    """Load as grayscale downscaled to `width` px (for profile analysis)."""
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("L")
        if im.width != width:
            im = im.resize((width, round(im.height * width / im.width)),
                           Image.Resampling.LANCZOS)
        return np.asarray(im)


def straighten(gray_img: Image.Image, angle: float) -> Image.Image:
    """Rotate a page and fill the corners with the tone of its paper.

    Black corners look like ink. White ones are brighter than old paper and
    take the top of the range from it when the contrast is stretched.
    """
    counts = np.cumsum(gray_img.histogram())
    paper = int(np.searchsorted(counts, counts[-1] / 2))  # the median
    return gray_img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=paper)


def contrast_stretch(gray_img: Image.Image, lo_pct: float = 1.0,
                     hi_pct: float = 99.0) -> Image.Image:
    """Spread the grey levels over the full range, but never fewer than ``MIN_LEVELS``."""
    arr = np.asarray(gray_img, dtype=np.float32)
    lo, hi = np.percentile(arr, [lo_pct, hi_pct])
    lo = min(lo, hi - MIN_LEVELS)
    if hi <= lo:
        return gray_img
    out = np.clip((arr - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def add_position_strip(img: Image.Image, y0_full: int, y1_full: int, H: int,
                       strip_w: int = 16) -> Image.Image:
    """Prepend a vertical grayscale strip encoding absolute page position.

    Row brightness = 255 * (full-res y / H): black at the page top,
    white at the bottom. The strip is generated for the full page and
    then sliced to the band, so a band's shade tells where it sits in
    the page at a glance — without any text for a vision model to
    misread or accidentally transcribe into the recipe. The strip is
    prepended, never overlaid, so no handwriting is covered.
    """
    h = img.height
    ys = y0_full + np.linspace(0, max(y1_full - y0_full, 1), h)
    strip = np.clip(np.round(255.0 * ys / H), 0, 255).astype(np.uint8)
    strip_img = Image.fromarray(
        np.repeat(strip[:, None], strip_w, axis=1), mode="L")
    out = Image.new("L", (img.width + strip_w, h))
    out.paste(strip_img, (0, 0))
    out.paste(img, (strip_w, 0))
    return out

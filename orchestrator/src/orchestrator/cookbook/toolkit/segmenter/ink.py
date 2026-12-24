"""Ink-mask extraction for handwritten recipe scans.

The scans are blue ballpoint on cream paper. Blue ink separates cleanly
from paper in channel space (high B relative to R and G), which a plain
grayscale threshold does not: paper texture and shadows get picked up.
So the primary mask is a channel-difference test, with a grayscale/Otsu
fallback if the blue mask looks implausible (e.g. a pencil page).

All functions work on BGR uint8 arrays (as returned by cv2.imread).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from shapes import Image, Mask


def blue_ink_mask(bgr: Image,
                  br_min: int = 20,
                  bg_min: int = 25,
                  b_max: int = 230) -> Mask:
    """Boolean mask of blue ink pixels.

    Defaults were calibrated on book1/page1 by sampling ink vs paper
    pixels. They are parameters, not page-specific hacks: if a future
    page uses a different pen, tune them once in the config.
    """
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    return (b - r > br_min) & (b - g > bg_min) & (b < b_max)


def grayscale_ink_mask(bgr: Image, max_density: float = 0.15) -> Mask:
    """Fallback: Otsu threshold on luminance. Ink = dark side."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = thr < 127
    # If Otsu inverted (paper darker than ink, pathological), take majority.
    if mask.mean() > max_density:
        mask = ~mask
    return mask


def plausible(mask: Mask, lo: float = 0.0005, hi: float = 0.12) -> bool:
    """Sanity check: a page of handwriting is ~0.5%-12% ink by area."""
    d = mask.mean()
    return bool(lo <= d <= hi)


def remove_specks(mask: Mask, min_area: int = 4) -> Mask:
    """Drop connected components smaller than min_area pixels.

    Kills dust/scan specks without touching real strokes (a real letter
    fragment at working resolution is well over this).
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = True
    return keep


def load_ink_mask(path: str, width: int = 2000, min_area: int = 4,
                  **mask_kwargs: int) -> tuple[Mask, float, str]:
    """Load an image, downscale to `width`, and return (mask, scale, method).

    scale = working_width / original_width, for mapping coordinates back.
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read {path}")
    orig_w, orig_h = img.shape[1], img.shape[0]
    scale = width / orig_w
    if scale < 1.0:
        small = cv2.resize(img, (width, int(round(orig_h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = img

    mask = blue_ink_mask(small, **mask_kwargs)
    method = "blue"
    if not plausible(mask):
        mask = grayscale_ink_mask(small)
        method = "grayscale-otsu"
    mask = remove_specks(mask, min_area=min_area)
    return mask, scale, method

"""Page geometry for prep.py: skew, ink bounding box, text lines, meta.json."""

from __future__ import annotations

import math
from typing import NamedTuple, TypedDict

import numpy as np
import numpy.typing as npt

Gray = npt.NDArray[np.uint8]


class Band(TypedDict):
    """One horizontal band view; y0/y1 are full-res rows."""
    view_file: str
    y0: int
    y1: int
    height: int


class TextLine(TypedDict):
    """One detected text line, in full-res pixels."""
    index: int
    y0: int
    y1: int
    x0: int
    x1: int
    band: int | None  # the band view that shows most of the line


class PageMeta(TypedDict, total=False):
    """meta.json. prep.py writes it, crop.py reads it (and copes without it)."""
    scan: str
    full_res: list[int]
    deskew_deg: float
    ink_bbox_full_res: list[int]
    work_width: int
    page_jpg: str
    halves: list[str]
    bands: list[Band]
    lines: list[TextLine]


class InkBox(NamedTuple):
    top: int
    left: int
    bottom: int
    right: int


def deskew_angle(gray_small: Gray, search: tuple[float, float] = (-3.0, 3.0),
                 step: float = 0.25) -> float:
    """Angle (degrees, clockwise-positive) maximizing row-projection variance."""
    ink = (gray_small < 200).astype(np.float32)
    best, best_score = 0.0, -1.0
    angles = np.arange(search[0], search[1] + 1e-9, step)
    h, w = ink.shape
    cy, cx = h / 2, w / 2
    for deg in angles:
        th = math.radians(deg)
        # Sample ink along rows rotated by `deg` via bilinear-free nearest map.
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        xr = cx + math.cos(th) * (xs - cx) + math.sin(th) * (ys - cy)
        yr = cy - math.sin(th) * (xs - cx) + math.cos(th) * (ys - cy)
        xi = np.clip(np.round(xr).astype(int), 0, w - 1)
        yi = np.clip(np.round(yr).astype(int), 0, h - 1)
        score = float(np.var(ink[yi, xi].sum(axis=1)))
        if score > best_score:
            best, best_score = float(deg), score
    return best


def ink_bbox(gray_small: Gray, min_density: float = 0.004) -> InkBox:
    """The ink region in the small image's coords."""
    ink = gray_small < 200
    row_d = ink.mean(axis=1)
    col_d = ink.mean(axis=0)
    rows = np.where(row_d > min_density)[0]
    cols = np.where(col_d > min_density)[0]
    if len(rows) == 0 or len(cols) == 0:
        return InkBox(0, 0, gray_small.shape[0], gray_small.shape[1])
    return InkBox(int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1)


def detect_lines(gray_small: Gray, scale: float, bands: list[Band]) -> list[TextLine]:
    """Text-line geometry from a downscaled (1200px) proxy of the deskewed page.

    Groups ink rows into lines by vertical gaps, then maps each group
    back to full-res coordinates. ``bands`` is the already-computed band
    list; each line records the band with the greatest overlap so a
    ``crop {"line": k}`` never needs a guessed y-range. Returns [] when
    no plausible lines are found (meta.json then simply omits them).

    Cursive lines have ascenders/descenders, so a row counts as ink if
    any appreciable ink is present; short gaps (within a line's
    ascender/descender span) are merged, and slivers too short to be a
    line are dropped.
    """
    ink = gray_small < 200
    ink_rows = np.where(ink.mean(axis=1) > 0.0015)[0]
    if len(ink_rows) == 0:
        return []
    groups = [[int(ink_rows[0])]]
    for r in ink_rows[1:]:
        r = int(r)
        if r - groups[-1][-1] <= 6:  # within-line gap (proxy px)
            groups[-1].append(r)
        else:
            groups.append([r])
    lines: list[TextLine] = []
    for group in groups:
        if len(group) < 3:
            continue
        y0 = int(round(group[0] * scale))
        y1 = int(round((group[-1] + 1) * scale))
        cols = np.where(ink[group[0]:group[-1] + 1].any(axis=0))[0]
        if len(cols):
            x0 = int(round(int(cols[0]) * scale))
            x1 = int(round((int(cols[-1]) + 1) * scale))
        else:
            x0, x1 = 0, int(round(gray_small.shape[1] * scale))
        band = None
        best = 0
        for i, b in enumerate(bands):
            overlap = max(0, min(y1, b["y1"]) - max(y0, b["y0"]))
            if overlap > best:
                band, best = i, overlap
        lines.append({"index": len(lines), "y0": y0, "y1": y1,
                      "x0": x0, "x1": x1, "band": band})
    return lines

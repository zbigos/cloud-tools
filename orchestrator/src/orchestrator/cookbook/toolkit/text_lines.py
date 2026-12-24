"""Find the written lines of a deskewed page, one entry per line.

``prep.py`` works on a grayscale proxy 1200 px wide, where a line of
handwriting is a few dozen rows tall. Rows with ink come in runs, but a run is
not yet a line:

- descenders reach into the ascenders of the next line, so one run can hold
  several lines: runs are split where the ink per row dips deeply;
- accents, dots and underlines stand apart from their letters, so one line can
  be several runs: slivers are joined to the nearest line.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

INK_BELOW = 200            # darker than this counts as ink
MIN_ROW_INK = 0.0015       # share of a row that must be ink
MIN_PART = 12              # rows; less than this is never a line on its own
DIP = 0.35                 # split where ink falls below this share of both sides
SLIVER = 0.45              # share of the usual line height

Rows = npt.NDArray[np.float64]
Spans = list[tuple[int, int]]


def line_spans(gray: npt.NDArray[np.uint8]) -> Spans:
    """``(first row, last row + 1)`` of every written line, top to bottom."""
    ink = (gray < INK_BELOW).sum(axis=1).astype(np.float64)
    parts = [part for run in _runs(ink > MIN_ROW_INK * gray.shape[1])
             for part in _split(ink, *run)]
    tall = [y1 - y0 for y0, y1 in parts if y1 - y0 >= MIN_PART]
    if not tall:
        return []
    return _join_slivers(parts, float(np.median(tall)))


def _runs(rows: npt.NDArray[np.bool_]) -> Spans:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], rows.astype(int), [0]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _split(ink: Rows, y0: int, y1: int) -> Spans:
    """Cut a run at its deepest dip, then look at both parts again."""
    if y1 - y0 < 2 * MIN_PART:
        return [(y0, y1)]
    smooth = np.convolve(ink[y0:y1], np.ones(3) / 3, mode="same")
    cuts = range(MIN_PART, y1 - y0 - MIN_PART + 1)
    depth = [smooth[c] / min(smooth[:c].max(), smooth[c:].max()) for c in cuts]
    best = int(np.argmin(depth))
    if depth[best] > DIP:
        return [(y0, y1)]
    cut = y0 + cuts[best]
    return _split(ink, y0, cut) + _split(ink, cut, y1)


def _join_slivers(parts: Spans, height: float) -> Spans:
    """Give parts too short for a line to the nearest one, or drop them as specks."""
    lines = [p for p in parts if p[1] - p[0] >= SLIVER * height]
    for y0, y1 in parts:
        if y1 - y0 >= SLIVER * height:
            continue
        gap, i = min((max(a - y1, y0 - b, 0), i) for i, (a, b) in enumerate(lines))
        if gap <= SLIVER * height:
            lines[i] = (min(lines[i][0], y0), max(lines[i][1], y1))
    return lines

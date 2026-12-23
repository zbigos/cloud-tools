"""Word segmentation inside a detected line band (deskewed coords).

Splits a line band into word boxes using the column projection of the
line's core strip (middle 50% of the band). The core strip avoids
ascenders/descenders of neighbouring lines leaking into the band, and
word gaps are wider than letter gaps. Cuts are placed at gap midpoints
and each word is then tightened to its own ink extents in the full band
(so ascenders/descenders are included in the crop).

This is a reading aid, not ground truth: an occasional over- or
under-split is acceptable as long as the reader also sees the whole
line. Threshold is configurable via `gap_frac` / `gap_min`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from shapes import Mask, WordBox

Run = tuple[int, int]  # (start, end_exclusive) column offsets


def _runs_and_gaps(col: Mask) -> tuple[list[Run], list[Run]]:
    """Return (ink_runs, gaps) as (start, end_exclusive) offset pairs."""
    runs: list[Run] = []
    gaps: list[Run] = []
    i, n = 0, len(col)
    while i < n:
        if col[i]:
            j = i
            while j < n and col[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            j = i
            while j < n and not col[j]:
                j += 1
            gaps.append((i, j))
            i = j
    return runs, gaps


def segment_words(mask: Mask, x0: int, y0: int, x1: int, y1: int,
                  core: tuple[float, float] = (0.25, 0.75),
                  gap_frac: float = 0.18, gap_min: float = 12, pad: int = 0,
                  validate: tuple[float, float] = (0.05, 0.95)) -> list[WordBox]:
    """Split band [x0,y0,x1,y1] (deskewed working coords) into word boxes.

    Gaps are found on the core strip (middle 50%), but a cut is only
    kept if the full-height strip `validate` (default: band minus its
    top/bottom 5%, where neighbouring-line ink hangs in) is also
    empty at the cut column. This rejects false cuts bridged by
    ascenders/descenders of the word itself, which show up as gaps
    in the core strip but not across the band.

    Returns a list of dicts with x0/y0/x1/y1 (inclusive, deskewed
    working-resolution px), in left-to-right order.
    """
    h = y1 - y0 + 1
    threshold = max(float(gap_min), gap_frac * h)
    cy0 = y0 + int(round(core[0] * h))
    cy1 = y0 + int(round(core[1] * h))
    cy0, cy1 = max(y0, cy0), min(y1, cy1)

    col: Mask = np.asarray(mask[cy0:cy1 + 1, x0:x1 + 1].any(axis=0))
    runs, gaps = _runs_and_gaps(col)
    if not runs:  # pathological: core strip empty; fall back to full band
        col = np.asarray(mask[y0:y1 + 1, x0:x1 + 1].any(axis=0))
        runs, gaps = _runs_and_gaps(col)

    vy0 = max(y0, y0 + int(round(validate[0] * h)))
    vy1 = min(y1, y0 + int(round(validate[1] * h)))

    # Cuts at midpoints of interior gaps at least `threshold` wide,
    # validated against the near-full-height strip.
    bounds = [x0 - 1]  # segment starts at first ink at/after this
    for gs, ge in gaps:
        if gs > 0 and ge < len(col) and (ge - gs) >= threshold:
            cut = x0 + (gs + ge) // 2
            if not mask[vy0:vy1 + 1, cut].any():
                bounds.append(cut)
    bounds.append(x1 + 1)

    words: list[WordBox] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sub = mask[y0:y1 + 1, a:b]
        if not sub.any():
            continue
        cols = np.flatnonzero(sub.any(axis=0))
        wx0, wx1 = a + int(cols[0]), a + int(cols[-1])
        # Tighten y to the word's own ink: grow from the core strip
        # upward/downward while rows have ink, stopping at the first
        # empty row. Neighbour-line ink in the same columns is
        # separated from the word by empty rows (the band was cut at
        # a profile valley), so this keeps ascenders/descenders but
        # not the next line.
        row_ink: Mask = np.asarray(sub[:, cols[0]:cols[-1] + 1].any(axis=1))
        core_lo = max(0, cy0 - y0)
        core_hi = min(len(row_ink) - 1, cy1 - y0)
        if not row_ink[core_lo:core_hi + 1].any():
            rows = np.flatnonzero(row_ink)
            wy0, wy1 = y0 + int(rows[0]), y0 + int(rows[-1])
        else:
            lo = core_lo
            while lo > 0 and row_ink[lo - 1]:
                lo -= 1
            hi = core_hi
            while hi < len(row_ink) - 1 and row_ink[hi + 1]:
                hi += 1
            wy0, wy1 = y0 + lo, y0 + hi
        words.append({
            "x0": max(0, wx0 - pad), "y0": max(0, wy0 - pad),
            "x1": wx1 + pad, "y1": wy1 + pad,
        })
    return words

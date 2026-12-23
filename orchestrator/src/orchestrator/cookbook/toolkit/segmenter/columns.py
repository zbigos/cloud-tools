"""Column detection via vertical projection.

A page may be one column, two columns, or have short side notes. Lines
must therefore be found per region, never assuming a line spans the
page width. A genuine column separator is a wide run of (near-)empty
columns that separates two substantial bodies of ink occupying similar
vertical ranges. A margin note fails that test: the note side has ink
in only a few rows, so the overlap of ink rows on the two sides is
small compared with their union. Blank margins fail too: there is no
ink on one side at all.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from shapes import Mask


def find_columns(mask: Mask,
                 min_gutter_width: int = 12,
                 empty_px: int = 3,
                 min_side_ink_rows_frac: float = 0.15,
                 min_overlap_frac: float = 0.45) -> list[tuple[int, int]]:
    """Split a deskewed ink mask into column regions.

    Returns a list of (x0, x1) column ranges in deskewed coordinates,
    trimmed to the ink extent of each region. Returns [(0, width)] when
    no separator qualifies (the single-column case).
    """
    h, w = mask.shape
    vproj = mask.sum(axis=0)
    empty = vproj <= empty_px

    # Candidate gutters: runs of empty columns wide enough to matter.
    candidates = []
    x = 0
    while x < w:
        if empty[x]:
            start = x
            while x < w and empty[x]:
                x += 1
            if x - start >= min_gutter_width:
                candidates.append((start, x))
        else:
            x += 1

    def ink_rows(x0: int, x1: int) -> Mask:
        return np.asarray(mask[:, x0:x1].any(axis=1))

    all_ink_rows = mask.any(axis=1)
    n_ink_rows = int(all_ink_rows.sum())
    if n_ink_rows == 0:
        return [(0, w)]

    separators = []
    for a, b in candidates:
        left = ink_rows(0, a)
        right = ink_rows(b, w)
        if left.sum() < min_side_ink_rows_frac * n_ink_rows:
            continue  # nothing substantial on the left
        if right.sum() < min_side_ink_rows_frac * n_ink_rows:
            continue  # nothing substantial on the right (blank margin)
        overlap = np.logical_and(left, right).sum()
        union = np.logical_or(left, right).sum()
        if union and overlap / union >= min_overlap_frac:
            separators.append((a, b))

    bounds = [0] + [b for _, b in separators] + [w]
    columns = []
    for x0, x1 in zip(bounds[:-1], bounds[1:]):
        # Trim each region to its own ink extent.
        sub = mask[:, x0:x1]
        cols_with_ink = np.where(sub.any(axis=0))[0]
        if len(cols_with_ink) == 0:
            continue
        columns.append((x0 + int(cols_with_ink[0]),
                        x0 + int(cols_with_ink[-1]) + 1))
    return columns or [(0, w)]

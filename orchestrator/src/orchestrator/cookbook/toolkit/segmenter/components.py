"""Connected-component extraction and tall-component splitting.

The blue-ink mask of a page yields a few hundred components: mostly
letter groups and words, a handful of components that bridge two lines
(a descender touching the next line, a line fused with its underline),
and a few pure rules (underlines). This module labels components and
splits the oversized ones at the row-profile valley where a thin
bridge or an inter-line gap lives. Splitting aggressively is safe:
pieces of one letter still cluster into the same line later.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from shapes import Mask


class Component:
    """One connected blob of ink: its box (``x1`` and ``y1`` exclusive), pixel count and centre."""

    __slots__ = ("x0", "y0", "x1", "y1", "area", "cx", "cy")

    def __init__(self, x0: int, y0: int, x1: int, y1: int, area: int,
                 cx: float, cy: float) -> None:
        self.x0, self.y0, self.x1, self.y1 = int(x0), int(y0), int(x1), int(y1)
        self.area = int(area)
        self.cx, self.cy = float(cx), float(cy)

    @property
    def width(self) -> int:
        """Of the box, in pixels."""
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        """Of the box, in pixels."""
        return self.y1 - self.y0

    def __repr__(self) -> str:
        return (f"Comp(x0={self.x0} y0={self.y0} x1={self.x1} y1={self.y1} "
                f"area={self.area})")


def label_components(mask: Mask, min_area: int = 4) -> list[Component]:
    """8-connected components of a boolean mask, dropping specks."""
    n, lab, stats, cen = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < min_area:
            continue
        out.append(Component(x, y, x + w, y + h, a, cen[i][0], cen[i][1]))
    return out


def estimate_line_height(comps: list[Component],
                         area_min: int = 200, pct: float = 90.0) -> float:
    """Typical line ink height from substantial components.

    Single-letter components are much shorter than a full line, so use
    the upper tail of heights among components with real ink mass
    (letter groups / words). Measured on page1 this gives ~89 px,
    matching the true line heights (80-100 px). Only needs to be
    accurate to ~±20%: it sets split thresholds, not final boxes.
    """
    heights = sorted(c.height for c in comps if c.area >= area_min)
    if len(heights) < 10:
        heights = sorted(c.height for c in comps if c.area >= 50)
    if len(heights) < 10:
        heights = sorted(c.height for c in comps)
    if not heights:
        return 50.0
    return float(np.percentile(heights, pct))


def _split_at_valley(sub: Mask, height_threshold: float,
                     valley_frac: float = 0.15) -> list[tuple[int, int]]:
    """Split a component's pixel mask (local coords) at a row-profile valley.

    Returns a list of (row_start, row_end) local row ranges. If no
    convincing valley exists in the interior, returns the whole range.
    """
    profile = sub.sum(axis=1).astype(np.float64)
    h = len(profile)
    if h <= height_threshold or profile.max() == 0:
        return [(0, h)]
    lo, hi = int(0.25 * h), int(0.75 * h)
    if hi <= lo:
        return [(0, h)]
    interior = profile[lo:hi]
    if interior.min() >= valley_frac * profile.max():
        return [(0, h)]  # no dip: genuinely tall letter, keep whole
    cut = lo + int(np.argmin(interior))
    # A real bridge/gap leaves both sides with substance.
    if cut < 8 or h - cut < 8:
        return [(0, h)]
    return [(0, cut), (cut, h)]


def _component_label(region: npt.NDArray[np.int32]) -> int:
    """Label id of the component owning the bbox's first ink pixel.

    The bbox is tight, so the topmost ink pixel (row-major scan) always
    belongs to this component, even when other components fall inside
    the bbox.
    """
    for row in region:
        ink_cols = np.where(row > 0)[0]
        if len(ink_cols):
            return int(row[ink_cols[0]])
    return 0


def _split_mask(sub: Mask, threshold: float,
                min_piece: int) -> list[tuple[int, Mask]]:
    """Recursively split a component pixel mask at valleys.

    Returns a list of (row_offset, piece_mask) in sub's coordinates.
    """
    ranges = _split_at_valley(sub, threshold)
    if len(ranges) == 1:
        return [(0, sub)] if sub.sum() >= min_piece else []
    out = []
    for r0, r1 in ranges:
        for off, piece in _split_mask(sub[r0:r1], threshold, min_piece):
            out.append((r0 + off, piece))
    return out


def split_tall(mask: Mask, comps: list[Component],
               line_height: float, factor: float = 1.15,
               min_piece: int = 5) -> list[Component]:
    """Split components taller than factor * line_height at valleys."""
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    threshold = factor * line_height
    out: list[Component] = []
    for c in comps:
        if c.height <= threshold:
            out.append(c)
            continue
        region = lab[c.y0:c.y1, c.x0:c.x1]
        comp_id = _component_label(region)
        if comp_id == 0:
            out.append(c)
            continue
        sub = region == comp_id
        for r0, piece in _split_mask(sub, threshold, min_piece):
            rows = np.where(piece.any(axis=1))[0]
            cols = np.where(piece.any(axis=0))[0]
            ys, xs = np.where(piece)
            out.append(Component(c.x0 + int(cols[0]), c.y0 + r0 + int(rows[0]),
                                 c.x0 + int(cols[-1]) + 1, c.y0 + r0 + int(rows[-1]) + 1,
                                 int(piece.sum()), c.x0 + xs.mean(),
                                 c.y0 + r0 + ys.mean()))
    return out

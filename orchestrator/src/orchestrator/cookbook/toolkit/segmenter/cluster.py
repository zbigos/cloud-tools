"""Finish peak-assigned component groups into line boxes.

For each peak's assigned components: split at large horizontal gaps
(columns and margin notes at the same baseline), drop rule-like
fragments (very wide, very thin single strokes = underlines), fit a
robust baseline slope from component bottoms, and emit a tight bbox.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import theilslopes

from components import Component

if TYPE_CHECKING:
    from shapes import LineBox


def _split_at_gaps(comps: list[Component], line_height: float,
                   gap_ratio: float = 2.0, gap_floor: float = 90.0,
                   gap_absolute: float = 130.0) -> list[list[Component]]:
    """Split one group into horizontal fragments.

    The floor (90 px at working resolution) sits above typical word
    gaps but below column gutters and the margin-note gap (~118 px).
    Splitting a line into two fragments is recoverable downstream;
    merging two fragments is not, so err toward splitting.
    """
    comps = sorted(comps, key=lambda c: c.x0)
    if len(comps) < 2:
        return [comps]
    gaps = [b.x0 - a.x1 for a, b in zip(comps[:-1], comps[1:])]
    median_gap = float(np.median(gaps))
    threshold = max(gap_ratio * median_gap, gap_floor)
    fragments, current = [], [comps[0]]
    for comp, gap in zip(comps[1:], gaps):
        if gap > threshold or gap > gap_absolute:
            fragments.append(current)
            current = [comp]
        else:
            current.append(comp)
    fragments.append(current)
    return fragments


def _is_rule(comps: list[Component], line_height: float) -> bool:
    """True if the fragment is a single wide, thin stroke (an underline)."""
    if len(comps) != 1:
        return False
    c = comps[0]
    return (c.width >= 6 * max(c.height, 1)
            and c.height < 0.45 * line_height
            and c.width > 100)


def _fit_slope(comps: list[Component]) -> float:
    """Robust slope of the baseline (component bottoms vs x-centre).

    Clamped to ±0.35 — beyond that it is not handwriting slant, it is
    a bad fit. Needs ≥3 components.
    """
    if len(comps) < 3:
        return 0.0
    x = np.array([c.cx for c in comps])
    y = np.array([float(c.y1) for c in comps])
    if np.ptp(x) == 0:
        return 0.0
    slope, *_ = theilslopes(y, x)
    return float(np.clip(slope, -0.35, 0.35))


def build_lines(groups: Iterable[tuple[float, list[Component]]],
                line_height: float, pad: int = 3) -> list[LineBox]:
    """Turn [(peak_y, [components]), ...] into line dicts."""
    lines: list[LineBox] = []
    for _peak, comps in groups:
        for frag in _split_at_gaps(comps, line_height):
            if _is_rule(frag, line_height):
                continue
            x0 = max(0, min(c.x0 for c in frag) - pad)
            x1 = max(c.x1 for c in frag) + pad
            y0 = max(0, min(c.y0 for c in frag) - pad)
            y1 = max(c.y1 for c in frag) + pad
            lines.append({
                "x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1),
                "slope": _fit_slope(frag),
                "n_components": len(frag),
                "ink_px": int(sum(c.area for c in frag)),
            })
    lines.sort(key=lambda d: (d["y0"], d["x0"]))
    return lines

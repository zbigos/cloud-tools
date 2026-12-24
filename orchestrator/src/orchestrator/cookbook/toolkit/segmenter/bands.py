"""Valley-cut line bands, tightened to ink.

The row profile of a deskewed column gives line centres as peaks
(minimum separation 0.35 * line_height, so close lines still split).
Bands are cut at the profile valley between neighbouring peaks, so
descenders/ascenders crossing into the next band's rows do not merge
lines. Thin bands (underlines, ascender spikes) are merged into the
following band. Each line box is the ink extent inside its band.

A band is split into two lines only at a column-scale horizontal gap
(>= 1.4 * line_height) with substantial ink on both sides: ordinary
word gaps in this handwriting are wide and overlap margin-note gaps,
so finer splitting shreds lines. Known v1 limitations, both visible
on page1: a margin note at the same baseline as its line stays merged
into that line, and one "bridge" fragment band can appear between two
lines written so tightly that ascenders + descenders form their own
profile peak.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage, signal

from components import Component

if TYPE_CHECKING:
    from shapes import Floats, LineBox, Mask


def _find_bands(profile: Floats, line_height: float,
                distance_frac: float = 0.35, prominence_frac: float = 0.04,
                height_frac: float = 0.03) -> list[tuple[int, int]]:
    smooth_win = int(np.clip(round(line_height / 18.0), 3, 5))
    if smooth_win % 2 == 0:
        smooth_win += 1
    smoothed = ndimage.uniform_filter1d(profile.astype(np.float64), size=smooth_win)
    peaks, _ = signal.find_peaks(
        smoothed,
        distance=max(1, int(distance_frac * line_height)),
        prominence=max(1.0, prominence_frac * smoothed.max()),
        height=max(1.0, height_frac * smoothed.max()),
    )
    ink_rows = np.where(profile > 0)[0]
    if len(peaks) == 0 or len(ink_rows) == 0:
        return [(int(ink_rows[0]), int(ink_rows[-1]) + 1)] if len(ink_rows) else []
    cuts = [int(ink_rows[0])]
    for a, b in zip(peaks[:-1], peaks[1:]):
        cuts.append(int(a + np.argmin(smoothed[a:b + 1])))
    cuts.append(int(ink_rows[-1]) + 1)
    return list(zip(cuts[:-1], cuts[1:]))


def _is_thin(profile: Floats, y0: int, y1: int, line_height: float,
             height_frac: float = 0.4, concentration: float = 0.85) -> bool:
    """Underline / ascender-spike band: short and ink concentrated."""
    if y1 - y0 >= height_frac * line_height:
        return False
    sub = profile[y0:y1]
    if sub.sum() == 0:
        return True
    win = int(0.3 * line_height)
    best = max(sub[i:i + win].sum() for i in range(max(1, len(sub) - win + 1)))
    return bool(best / sub.sum() > concentration)


def _merge_thin(bands: list[tuple[int, int]], profile: Floats,
                line_height: float) -> list[tuple[int, int]]:
    """Merge thin bands into the following band (previous if last)."""
    out: list[list[int]] = []
    pending_thin = None
    for y0, y1 in bands:
        if _is_thin(profile, y0, y1, line_height):
            pending_thin = (y0, y1)
            continue
        if pending_thin is not None:
            y0 = pending_thin[0]
            pending_thin = None
        out.append([y0, y1])
    if pending_thin is not None and out:
        out[-1][1] = pending_thin[1]
    return [(a, b) for a, b in out]


def _split_at_column_gaps(comps: list[Component], line_height: float,
                          gap_frac: float = 1.4,
                          min_side_comps: int = 3) -> list[list[Component]]:
    """Split a band's components at column-scale gaps only."""
    comps = sorted(comps, key=lambda c: c.x0)
    if len(comps) < 2 * min_side_comps:
        return [comps]
    threshold = gap_frac * line_height
    fragments, current = [], [comps[0]]
    for comp in comps[1:]:
        if comp.x0 - current[-1].x1 > threshold and len(current) >= min_side_comps:
            fragments.append(current)
            current = [comp]
        else:
            current.append(comp)
    # Only split if the trailing fragment is substantial too.
    if len(current) >= min_side_comps:
        fragments.append(current)
        return fragments
    if fragments:
        fragments[-1] = fragments[-1] + current
        return fragments
    return [comps]


def segment_column(mask_region: Mask, comps: list[Component],
                   line_height: float, pad: int = 3) -> list[LineBox]:
    """Segment one column mask into line dicts (region coordinates)."""
    profile = mask_region.sum(axis=1).astype(np.float64)
    bands = _merge_thin(_find_bands(profile, line_height), profile, line_height)
    lines: list[LineBox] = []
    for y0, y1 in bands:
        sub = mask_region[y0:y1]
        if not sub.any():
            continue
        rows = np.where(sub.any(axis=1))[0]
        cols = np.where(sub.any(axis=0))[0]
        band_comps = [c for c in comps if y0 <= c.cy < y1]
        fragments = _split_at_column_gaps(band_comps, line_height)
        for fi, frag in enumerate(fragments):
            if not frag:
                continue
            if len(fragments) == 1:
                # x-extent from the band's ink columns: components whose
                # centroid falls outside the band (e.g. a tall capital
                # split by split_tall) still contribute ink inside it.
                x0, x1 = int(cols[0]) - pad, int(cols[-1]) + 1 + pad
            else:
                # Split band: take ink between the midpoints of the
                # gaps separating this fragment from its neighbours.
                left = 0
                if fi > 0:
                    left = (max(c.x1 for c in fragments[fi - 1])
                            + min(c.x0 for c in frag)) // 2
                right = sub.shape[1]
                if fi < len(fragments) - 1:
                    right = (max(c.x1 for c in frag)
                             + min(c.x0 for c in fragments[fi + 1])) // 2
                in_range = cols[(cols >= left) & (cols < right)]
                x0 = int(in_range[0]) - pad if len(in_range) else min(c.x0 for c in frag) - pad
                x1 = int(in_range[-1]) + 1 + pad if len(in_range) else max(c.x1 for c in frag) + pad
            lines.append({
                "x0": max(0, x0),
                "y0": max(0, y0 + int(rows[0]) - pad),
                "x1": x1,
                "y1": min(mask_region.shape[0], y0 + int(rows[-1]) + 1 + pad),
                "slope": 0.0,
                "n_components": len(frag),
                "ink_px": int(sub.sum()),
            })
    lines.sort(key=lambda d: (d["y0"], d["x0"]))
    return lines

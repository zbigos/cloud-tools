"""Line segmentation within one (already deskewed) column region.

Method: horizontal projection profile -> estimate the line pitch from
the profile's autocorrelation -> find peaks with a minimum distance
tied to the pitch -> cut each line band at the projection *valley*
between neighbouring peaks. Cutting at valleys (rather than thresholding
the profile at zero) is what keeps descenders/ascenders that cross into
the next line's rows from merging two lines into one band: the ink
between the lines is sparse, so the valley still exists even when the
profile never reaches zero.

No line is assumed to span the region width; each box's x-extent comes
from the ink actually inside its band.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage, signal

if TYPE_CHECKING:
    from shapes import Floats, Mask, RegionLine


def estimate_pitch(profile: Floats,
                   min_pitch: float, max_pitch: float) -> float:
    """Dominant line spacing from the autocorrelation of the profile.

    Takes the first prominent autocorrelation peak inside the plausible
    lag range (the first peak is the pitch itself; later peaks are its
    multiples). Falls back to the middle of the range if none stands out.
    """
    p = profile.astype(np.float64)
    p = p - p.mean()
    if p.size < 4 or not np.any(p):
        return (min_pitch + max_pitch) / 2.0
    corr = np.correlate(p, p, mode="full")[len(p) - 1:]
    lo, hi = int(max(1, min_pitch)), int(min(len(corr) - 1, max_pitch))
    if hi <= lo:
        return (min_pitch + max_pitch) / 2.0
    segment = corr[lo:hi + 1]
    peaks, props = signal.find_peaks(segment, prominence=0.1 * segment.max())
    if len(peaks) and peaks[0] > 0:
        return float(lo + peaks[0])
    return float(lo + np.argmax(segment))


def _find_bands(profile: Floats, pitch: float) -> list[tuple[int, int]]:
    """Return (y0, y1) bands in profile coordinates, cut at valleys."""
    smooth_win = int(np.clip(round(pitch / 15.0), 3, 9))
    if smooth_win % 2 == 0:
        smooth_win += 1
    smoothed = ndimage.uniform_filter1d(profile.astype(np.float64),
                                        size=smooth_win)

    ink_rows = np.where(profile > 0)[0]
    if len(ink_rows) == 0:
        return []
    if len(ink_rows) <= pitch:  # one line's worth of ink: single band
        return [(int(ink_rows[0]), int(ink_rows[-1]) + 1)]

    peaks, _ = signal.find_peaks(
        smoothed,
        distance=max(1, int(0.6 * pitch)),
        prominence=max(1.0, 0.08 * smoothed.max()),
        height=max(1.0, 0.04 * smoothed.max()),
    )
    if len(peaks) == 0:
        return [(int(ink_rows[0]), int(ink_rows[-1]) + 1)]

    cuts = [int(ink_rows[0])]
    for a, b in zip(peaks[:-1], peaks[1:]):
        cuts.append(int(a + np.argmin(smoothed[a:b + 1])))
    cuts.append(int(ink_rows[-1]) + 1)
    return list(zip(cuts[:-1], cuts[1:]))


def segment_region(mask: Mask, pitch_range: tuple[float, float] | None = None,
                   pad: int = 3) -> list[RegionLine]:
    """Segment one column region (deskewed mask slice) into line boxes.

    Returns a list of dicts with keys y0, y1, x0, x1 (region-relative,
    tight to the ink plus `pad`), ink_px, height.
    """
    h, w = mask.shape
    if not mask.any():
        return []
    profile = mask.sum(axis=1).astype(np.float64)
    if pitch_range is None:
        pitch_range = (0.015 * h, 0.12 * h)
    pitch = estimate_pitch(profile, *pitch_range)

    lines: list[RegionLine] = []
    for y0, y1 in _find_bands(profile, pitch):
        sub = mask[y0:y1, :]
        if not sub.any():
            continue
        ink_px = int(sub.sum())
        if ink_px < 10:
            continue
        rows = np.where(sub.any(axis=1))[0]
        cols = np.where(sub.any(axis=0))[0]
        top, bottom = y0 + int(rows[0]), y0 + int(rows[-1]) + 1
        if bottom - top < 0.35 * pitch and ink_px < 0.002 * w * h:
            continue  # speck / fragment, not a line
        lines.append({
            "y0": max(0, top - pad), "y1": min(h, bottom + pad),
            "x0": max(0, int(cols[0]) - pad), "x1": min(w, int(cols[-1]) + 1 + pad),
            "ink_px": ink_px, "height": bottom - top,
        })
    return lines

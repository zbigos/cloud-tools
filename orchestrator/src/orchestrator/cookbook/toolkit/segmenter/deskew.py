"""Global skew estimation and correction.

Scanner shift / page rotation is a single rigid rotation, so it can be
fixed once with one global angle. Individual handwriting crookedness
(line-to-line slope variation) is a separate problem and is handled
later, per line.

Angle estimation uses the projection-profile sharpness criterion:
rotating a text image by its true skew maximises the sum of squared
differences of consecutive values of the row projection. This works
well on handwriting because lines still form horizontal bands.

The composed transform (optional 90-degree orientation fix, then skew
rotation with canvas expansion) is returned as an affine matrix mapping
original working-resolution coordinates -> deskewed coordinates, so
results can be mapped back exactly with cv2.invertAffineTransform.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from shapes import Floats, Mask


def _profile_sharpness(mask: Mask, axis: int) -> float:
    """Sum of squared first differences of the projection along `axis`."""
    prof = mask.sum(axis=axis).astype(np.float64)
    d = np.diff(prof)
    return float(np.sum(d * d))


def needs_rotation_90(mask: Mask) -> bool:
    """True if the page looks sideways: column profile much peakier than
    row profile. (For normal text pages the row profile is peakier.)"""
    return _profile_sharpness(mask, axis=1) > 1.3 * _profile_sharpness(mask, axis=0)


def _rotate_mask(mask: Mask, angle_deg: float,
                 expand: bool) -> tuple[Mask, Floats]:
    """Rotate boolean mask; returns (rotated_mask, affine working->rotated)."""
    h, w = mask.shape
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    if expand:
        cos_a, sin_a = abs(np.cos(np.deg2rad(angle_deg))), abs(np.sin(np.deg2rad(angle_deg)))
        new_w = int(round(h * sin_a + w * cos_a))
        new_h = int(round(h * cos_a + w * sin_a))
        m[0, 2] += (new_w / 2.0 - center[0])
        m[1, 2] += (new_h / 2.0 - center[1])
        out_shape = (new_h, new_w)
    else:
        out_shape = (h, w)
    # cv2.warpAffine takes dsize as (width, height), NOT (h, w).
    rotated = cv2.warpAffine(mask.astype(np.uint8), m, (out_shape[1], out_shape[0]),
                             flags=cv2.INTER_NEAREST, borderValue=0)
    return rotated.astype(bool), m


def estimate_skew(mask: Mask, search_width: int = 1000,
                  angle_range: float = 8.0, coarse_step: float = 0.5,
                  fine_step: float = 0.1) -> float:
    """Estimate the skew angle (degrees) that straightens the text.

    Two-stage search on a downscaled copy of the mask: coarse scan then
    fine scan around the coarse optimum, then parabolic interpolation
    through the three best points for sub-step accuracy.
    """
    h, w = mask.shape
    if w > search_width:
        scale = search_width / w
        small = cv2.resize(mask.astype(np.uint8),
                           (search_width, int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
        small = small > 0.25
    else:
        small = mask

    def score(angle: float) -> float:
        rot, _ = _rotate_mask(small, angle, expand=False)
        return _profile_sharpness(rot, axis=1)

    angles = np.arange(-angle_range, angle_range + 1e-9, coarse_step)
    scores = [score(a) for a in angles]
    best = float(angles[int(np.argmax(scores))])

    fine = np.arange(best - coarse_step, best + coarse_step + 1e-9, fine_step)
    fscores = [score(a) for a in fine]
    bi = int(np.argmax(fscores))
    if 0 < bi < len(fine) - 1:
        y0, y1, y2 = fscores[bi - 1], fscores[bi], fscores[bi + 1]
        denom = (y0 - 2 * y1 + y2)
        if denom != 0:
            best = float(fine[bi] + 0.5 * fine_step * (y0 - y2) / denom)
        else:
            best = float(fine[bi])
    else:
        best = float(fine[bi])
    return best


def deskew(mask: Mask, angle_deg: float) -> tuple[Mask, Floats]:
    """Rotate mask by angle_deg with canvas expansion.

    Returns (deskewed_mask, affine_matrix) where the matrix maps
    original working-resolution coordinates to deskewed coordinates.
    """
    return _rotate_mask(mask, angle_deg, expand=True)


def compose(a: Floats, b: Floats) -> Floats:
    """Affine that applies a first, then b:  p' = b(a(p))."""
    return (np.vstack([b, [0, 0, 1]]) @ np.vstack([a, [0, 0, 1]]))[:2]


def rotate_90(mask: Mask, clockwise: bool = True) -> tuple[Mask, Floats]:
    """Rotate by exactly 90 degrees; returns (mask, affine)."""
    code = cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE
    h, w = mask.shape
    rotated = cv2.rotate(mask.astype(np.uint8), code).astype(bool)
    if clockwise:  # (x, y) -> (h-1-y, x)
        m = np.array([[0.0, -1.0, h - 1], [1.0, 0.0, 0.0]])
    else:          # (x, y) -> (y, w-1-x)
        m = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, w - 1]])
    return rotated, m


def map_points(points: Floats, affine: Floats) -> Floats:
    """Apply an affine matrix to Nx2 points."""
    ones = np.ones((len(points), 1))
    return np.hstack([points, ones]) @ affine.T

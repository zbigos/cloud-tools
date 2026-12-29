"""Array aliases and record shapes shared by the segmenter modules.

Only type checkers need this module: the others import it under
``TYPE_CHECKING``, so running a script never loads it.
"""

from typing import NotRequired, TypedDict

import numpy as np
import numpy.typing as npt

Mask = npt.NDArray[np.bool_]       # ink mask, rows x columns
Image = npt.NDArray[np.uint8]      # BGR or grayscale pixels, as cv2 reads them
Floats = npt.NDArray[np.float64]   # projection profile, 2x3 affine matrix or Nx2 points


class WordBox(TypedDict):
    """Word extent in deskewed working pixels, both ends inclusive."""
    x0: int
    y0: int
    x1: int
    y1: int


class RegionLine(TypedDict):
    """One line from ``lines.segment_region``, relative to its column region."""
    x0: int
    y0: int
    x1: int
    y1: int
    ink_px: int
    height: int


class LineBox(TypedDict):
    """One line in deskewed working pixels."""
    x0: int
    y0: int
    x1: int
    y1: int
    slope: float
    n_components: int | None
    ink_px: int
    column: NotRequired[int]


class PageLine(TypedDict):
    """One line of ``lines.json``, mapped back to the original scan."""
    line: int
    column: int
    bbox_original: list[int]
    quad_original: list[list[int]]
    bbox_deskewed: list[int]
    slope_deskewed: float
    ink_px: int | None
    n_components: int | None


class ColumnRange(TypedDict):
    """One text column, in deskewed working pixels."""

    index: int
    x0_deskewed: int
    x1_deskewed: int


class PageSegmentation(TypedDict):
    """The whole of ``lines.json``."""
    page: str
    source: str
    source_size: list[int]
    working_width: int
    scale: float
    ink_method: str
    orientation_90: bool
    skew_degrees: float
    lines: list[PageLine]
    method: NotRequired[str]
    line_height_deskewed: NotRequired[float]
    columns: NotRequired[list[ColumnRange]]

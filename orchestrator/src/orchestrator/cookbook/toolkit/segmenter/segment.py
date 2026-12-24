"""Line-segmentation pipeline for handwritten recipe scans.

Usage:
    python3 -I segmenter/segment.py INPUT.png --out-dir OUT_DIR [--width 2000]
        [--method bands|projection] [--json lines.json]
        [--overlay overlay.jpg] [--save-mask]

Default method `bands`: deskew, label ink components, split the few that
bridge lines, find columns, then cut each column into line bands at the
row-profile valleys (see bands.py).

Fallback method `projection`: deskew, vertical-projection columns,
horizontal-projection peak/valley lines. Kept for comparison.

Writes a JSON with one entry per line: `quad_original` (4 corners in
original full-resolution coordinates, slope-sheared) and
`bbox_original` (axis-aligned box), plus transform metadata; and a
debug overlay with numbered boxes on a downscaled copy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import TYPE_CHECKING, NamedTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

import columns as columns_mod
import components as components_mod
import deskew as deskew_mod
import ink as ink_mod
import lines as lines_mod

if TYPE_CHECKING:
    from shapes import Floats, Image, LineBox, Mask, PageLine, PageSegmentation

PALETTE = [(230, 25, 25), (25, 120, 220), (40, 170, 40), (200, 130, 0),
           (170, 40, 200), (0, 180, 190), (220, 60, 160), (120, 120, 20)]


class DeskewedPage(NamedTuple):
    """An upright, straightened ink mask and how it was made from the scan."""
    mask: Mask
    scale: float                # working width / original width
    method: str                 # which ink mask was used
    orientation_90: bool
    angle: float                # skew, degrees
    total_affine: Floats        # original working-resolution -> deskewed coords
    orig_size: tuple[int, int]  # (width, height)


def _deskew_mask(path: str, width: int, skew_range: float) -> DeskewedPage:
    """Load ink mask, fix orientation and skew."""
    mask, scale, method = ink_mod.load_ink_mask(path, width=width)
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"cannot read {path}")
    orig_h, orig_w = gray.shape
    orientation_90 = False
    total = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    if deskew_mod.needs_rotation_90(mask):
        mask, m90 = deskew_mod.rotate_90(mask, clockwise=True)
        total = deskew_mod.compose(total, m90)
        orientation_90 = True
    angle = deskew_mod.estimate_skew(mask, angle_range=skew_range)
    mask, m_skew = deskew_mod.deskew(mask, angle)
    total = deskew_mod.compose(total, m_skew)
    return DeskewedPage(mask, scale, method, orientation_90, angle, total,
                        (int(orig_w), int(orig_h)))


def _to_original(corners_deskewed: Floats, inv_total: Floats, scale: float) -> Floats:
    return deskew_mod.map_points(np.asarray(corners_deskewed, dtype=float),
                                 inv_total) / scale


def _sheared_quad(x0: int, y0: int, x1: int, y1: int, slope: float) -> Floats:
    cx = (x0 + x1) / 2.0
    return np.array([[x0, y0 + slope * (x0 - cx)],
                     [x1, y0 + slope * (x1 - cx)],
                     [x1, y1 + slope * (x1 - cx)],
                     [x0, y1 + slope * (x0 - cx)]], dtype=float)


def _finish(path: str, width: int, page: DeskewedPage,
            deskewed_lines: list[LineBox]) -> PageSegmentation:
    """Map deskewed line dicts (x0,y0,x1,y1,slope) to original coords."""
    inv_total = cv2.invertAffineTransform(page.total_affine)
    out: list[PageLine] = []
    for d in deskewed_lines:
        quad = _sheared_quad(d["x0"], d["y0"], d["x1"], d["y1"], d.get("slope", 0.0))
        orig = _to_original(quad, inv_total, page.scale)
        out.append({
            "line": len(out) + 1,
            "column": d.get("column", 0),
            "bbox_original": [int(round(v)) for v in
                              (orig[:, 0].min(), orig[:, 1].min(),
                               orig[:, 0].max(), orig[:, 1].max())],
            "quad_original": [[int(round(x)), int(round(y))] for x, y in orig],
            "bbox_deskewed": [int(d["x0"]), int(d["y0"]), int(d["x1"]), int(d["y1"])],
            "slope_deskewed": round(float(d.get("slope", 0.0)), 4),
            "ink_px": d.get("ink_px"),
            "n_components": d.get("n_components"),
        })
    return {
        "page": os.path.splitext(os.path.basename(path))[0],
        "source": path,
        "source_size": list(page.orig_size),
        "working_width": width,
        "scale": page.scale,
        "ink_method": page.method,
        "orientation_90": page.orientation_90,
        "skew_degrees": round(page.angle, 3),
        "lines": out,
    }


def run_bands(path: str, width: int = 2000, skew_range: float = 8.0,
              pad: int = 3) -> tuple[PageSegmentation, Mask]:
    """The default method. Returns the lines, and the straightened ink mask they were found in."""
    import bands as bands_mod
    page = _deskew_mask(path, width, skew_range)
    mask = page.mask
    comps = components_mod.label_components(mask)
    line_height = components_mod.estimate_line_height(comps)
    comps = components_mod.split_tall(mask, comps, line_height)
    col_ranges = columns_mod.find_columns(mask)
    deskewed: list[LineBox] = []
    for ci, (cx0, cx1) in enumerate(col_ranges):
        region_comps = [c for c in comps if cx0 <= c.cx < cx1]
        for line in bands_mod.segment_column(mask[:, cx0:cx1], region_comps,
                                             line_height, pad=pad):
            line["x0"] += cx0
            line["column"] = ci
            deskewed.append(line)
    result = _finish(path, width, page, deskewed)
    result["method"] = "bands"
    result["line_height_deskewed"] = round(line_height, 1)
    result["columns"] = [{"index": i, "x0_deskewed": int(a), "x1_deskewed": int(b)}
                         for i, (a, b) in enumerate(col_ranges)]
    return result, mask


def run_projection(path: str, width: int = 2000, skew_range: float = 8.0,
                   pad: int = 3) -> tuple[PageSegmentation, Mask]:
    """The older method, for comparison. Returns the same as :func:`run_bands`."""
    page = _deskew_mask(path, width, skew_range)
    mask = page.mask
    col_ranges = columns_mod.find_columns(mask)
    deskewed: list[LineBox] = []
    for ci, (cx0, cx1) in enumerate(col_ranges):
        for seg in lines_mod.segment_region(mask[:, cx0:cx1], pad=pad):
            deskewed.append({"x0": cx0 + seg["x0"], "y0": seg["y0"],
                             "x1": cx0 + seg["x1"], "y1": seg["y1"],
                             "slope": 0.0, "column": ci,
                             "ink_px": seg["ink_px"],
                             "n_components": None})
    result = _finish(path, width, page, deskewed)
    result["method"] = "projection"
    result["columns"] = [{"index": i, "x0_deskewed": int(a), "x1_deskewed": int(b)}
                         for i, (a, b) in enumerate(col_ranges)]
    return result, mask


def make_overlay(input_path: str, result: PageSegmentation, width: int = 2000) -> Image:
    """Downscaled original with numbered line quads drawn on it."""
    img = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read {input_path}")
    if img.shape[1] != width:
        scale = width / img.shape[1]
        img = cv2.resize(img, (width, int(round(img.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA)
    scale = width / result["source_size"][0]
    for line in result["lines"]:
        quad = np.array(line["quad_original"], dtype=np.float32) * scale
        color = PALETTE[(line["line"] - 1) % len(PALETTE)]
        cv2.polylines(img, [quad.astype(np.int32)], True, color, 3)
        cv2.putText(img, str(line["line"]), quad[0].astype(int),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 4, cv2.LINE_AA)
    return img


def main() -> None:
    """Segment one scan; write the JSON and the overlay."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="scan image (png/jpg)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--width", type=int, default=2000)
    ap.add_argument("--method", choices=["bands", "projection"],
                    default="bands")
    ap.add_argument("--json", default="lines.json")
    ap.add_argument("--overlay", default="overlay.jpg")
    ap.add_argument("--skew-range", type=float, default=8.0)
    ap.add_argument("--pad", type=int, default=3)
    ap.add_argument("--save-mask", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    runner = run_bands if args.method == "bands" else run_projection
    result, mask = runner(args.input, width=args.width,
                          skew_range=args.skew_range, pad=args.pad)

    json_path = os.path.join(args.out_dir, args.json)
    with open(json_path, "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    cv2.imwrite(os.path.join(args.out_dir, args.overlay),
                make_overlay(args.input, result, width=args.width))
    if args.save_mask:
        cv2.imwrite(os.path.join(args.out_dir, "ink_mask.png"),
                    (mask.astype(np.uint8) * 255))

    print(f"method={result['method']}  ink: {result['ink_method']}  "
          f"scale={result['scale']:.4f}  rot90={result['orientation_90']}  "
          f"skew={result['skew_degrees']} deg")
    if "line_height_deskewed" in result:
        print(f"line_height_deskewed={result['line_height_deskewed']}  "
              f"columns: {len(result['columns'])}  lines: {len(result['lines'])}")
    else:
        print(f"columns: {len(result['columns'])}  lines: {len(result['lines'])}")
    print(f"wrote {json_path} and {os.path.join(args.out_dir, args.overlay)}")


if __name__ == "__main__":
    main()

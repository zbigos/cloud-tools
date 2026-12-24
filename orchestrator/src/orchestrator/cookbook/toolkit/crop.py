#!/usr/bin/env python3
"""Crop a 1:1 detail region from a scan, in deskewed full-res coords.

Coordinates are in the same frame as work/<stem>/meta.json band y0/y1
(the deskewed, contrast-stretched full-res image). The scan is re-deskewed
using meta.json's deskew_deg, then cropped at native resolution and saved
as JPEG q95. Every crop is appended to <out-dir>/manifest.json so rounds
of crops are auditable.

Usage:
    python3 -I crop.py <scan.png> x0 y0 x1 y1 \
        --out-dir work/<stem>/crops --name line20_word2

    python3 -I crop.py <scan.png> --out-dir work/<stem>/crops \
        --spec line01:0:500:6600:1000 --spec line02:0:1100:6600:1600 ...

    python3 -I crop.py <scan.png> --out-dir work/<stem>/crops \
        --band 3 --name band03_full

    python3 -I crop.py <scan.png> --out-dir work/<stem>/crops \
        --band-spec band02_full:2 --band-spec band03_full:3 ...

--band N crops the whole Nth band (0-based, from work/<stem>/meta.json
band y0/y1, full width, --pad on all sides). Use it instead of
estimating line/band coordinates by eye: agents' display->full-res
estimates run ~150-200 px too far left and projection cores miss
ascenders/descenders by the same amount.

x0..y1 are full-res pixel coordinates (clamped to the image). A pad of
--pad px (default 40) is added on all sides. The multi-spec form loads,
deskews and contrast-stretches the scan ONCE for all crops — the single
form pays that ~10-15 s cost per crop, which dominated tool time in
the medium pass-1 trace.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import TYPE_CHECKING, NamedTuple, TypedDict

import numpy as np
from PIL import Image, ImageOps

# python -I puts neither this folder nor the CWD on sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prep_image import contrast_stretch, straighten

if TYPE_CHECKING:
    from prep_layout import PageMeta

Image.MAX_IMAGE_PIXELS = None

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in full-res pixels


class CropJob(NamedTuple):
    """One crop to make, before padding."""

    name: str
    box: Box


class DeskewedScan(NamedTuple):
    """The straightened page and its size in pixels."""

    image: Image.Image
    width: int
    height: int


class ManifestEntry(TypedDict):
    """One crop in <out-dir>/manifest.json."""
    name: str
    file: str
    box_full_res: list[int]
    requested: list[int]
    bands_overlapped: list[int]
    pad: int
    deskew_deg: float
    image_size: list[int]


def load_deskewed(scan: str, stem: str, angle: float) -> DeskewedScan:
    """Deskewed + contrast-stretched grayscale, cached per scan.

    Loading, rotating and percentile-stretching a 70-143 MP scan costs
    ~10-15 s per crop.py invocation. The result is cached as a raw
    uint8 .npy under work/<stem>/.cache/, keyed on source size/mtime
    and deskew angle, so repeat crops load in well under a second.
    """
    cache_dir = os.path.join("work", stem, ".cache")
    npy = os.path.join(cache_dir, "deskewed.npy")
    meta_path = os.path.join(cache_dir, "meta.json")
    key = {"source": os.path.abspath(scan),
           "size": os.path.getsize(scan),
           "mtime": os.path.getmtime(scan),
           "deskew_deg": angle}
    if os.path.exists(npy) and os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                if json.load(f) == key:
                    cached = Image.fromarray(np.load(npy))
                    return DeskewedScan(cached, *cached.size)
        except Exception:
            pass  # corrupt/stale cache: fall through and rebuild
    with Image.open(scan) as src:
        im = ImageOps.exif_transpose(src).convert("L")
        if abs(angle) > 0.3:
            im = straighten(im, angle)
        im = contrast_stretch(im)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(npy, np.asarray(im))
    with open(meta_path, "w") as f:
        json.dump(key, f)
    print(f"cache built: {npy}")
    return DeskewedScan(im, *im.size)


def parse_spec(spec: str) -> CropJob:
    """``NAME:X0:Y0:X1:Y1``."""
    name, *coords = spec.split(":")
    if len(coords) != 4:
        raise SystemExit(f"--spec must be NAME:X0:Y0:X1:Y1, got {spec!r}")
    x0, y0, x1, y1 = (int(c) for c in coords)
    return CropJob(name, (x0, y0, x1, y1))


def parse_band_spec(spec: str) -> tuple[str, int]:
    """``NAME:BAND_INDEX``."""
    name, idx = spec.split(":")
    return name, int(idx)


def parse_line_spec(spec: str) -> tuple[str, int]:
    """``NAME:LINE_INDEX``."""
    name, idx = spec.split(":")
    return name, int(idx)


def bands_overlapped(meta: PageMeta, x0: int, y0: int, x1: int, y1: int) -> list[int]:
    """Indices of meta.json bands whose [y0, y1] intersects [y0, y1]."""
    return [i for i, b in enumerate(meta.get("bands", []))
            if b["y0"] < y1 and y0 < b["y1"]]


def main() -> None:
    """Make the crops and add them to the manifest."""
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("coords", nargs="*", type=int,
                    help="single crop: x0 y0 x1 y1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--spec", action="append", default=[],
                    help="multi-crop: NAME:X0:Y0:X1:Y1 (repeatable)")
    ap.add_argument("--band", type=int, default=None,
                    help="single crop: whole Nth band (0-based) from "
                         "work/<stem>/meta.json, full width")
    ap.add_argument("--band-spec", action="append", default=[],
                    help="multi-crop: NAME:BAND_INDEX (repeatable)")
    ap.add_argument("--line", type=int, default=None,
                    help="single crop: whole Kth text line (0-based) from "
                         "work/<stem>/meta.json per-line geometry")
    ap.add_argument("--line-spec", action="append", default=[],
                    help="multi-crop: NAME:LINE_INDEX (repeatable)")
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.scan))[0]
    meta_path = os.path.join("work", stem, "meta.json")
    angle = 0.0
    meta: PageMeta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
            angle = meta.get("deskew_deg", 0.0)

    def band_job(name: str, idx: int) -> CropJob:
        bands = meta.get("bands", [])
        if not 0 <= idx < len(bands):
            raise SystemExit(f"--band {idx}: meta.json has {len(bands)} bands")
        b = bands[idx]
        return CropJob(name, (0, b["y0"], 10 ** 9, b["y1"]))  # x1 clamped to W below

    def line_job(name: str, idx: int) -> CropJob:
        lines = meta.get("lines", [])
        if not lines:
            raise SystemExit("--line: meta.json has no per-line geometry "
                             "(run prep.py again)")
        if not 0 <= idx < len(lines):
            raise SystemExit(f"--line {idx}: meta.json has {len(lines)} lines")
        ln = lines[idx]
        return CropJob(name, (ln.get("x0", 0), ln["y0"], ln.get("x1", 10 ** 9), ln["y1"]))

    if args.band_spec or args.line_spec:
        jobs = [band_job(*parse_band_spec(s)) for s in args.band_spec] + \
               [line_job(*parse_line_spec(s)) for s in args.line_spec]
    elif args.band is not None:
        jobs = [band_job(args.name or f"band_{args.band:02d}_full",
                         args.band)]
    elif args.line is not None:
        jobs = [line_job(args.name or f"line_{args.line:02d}_full", args.line)]
    elif args.spec:
        jobs = [parse_spec(s) for s in args.spec]
    elif len(args.coords) == 4:
        x0, y0, x1, y1 = args.coords
        jobs = [CropJob(args.name or f"crop_{x0}_{y0}_{x1}_{y1}",
                        (x0, y0, x1, y1))]
    else:
        ap.error("give 4 positional coords, --spec, --band, or --band-spec")

    os.makedirs(args.out_dir, exist_ok=True)
    im, W, H = load_deskewed(args.scan, stem, angle)
    manifest = os.path.join(args.out_dir, "manifest.json")
    entries: list[ManifestEntry] = []
    if os.path.exists(manifest):
        with open(manifest) as f:
            entries = json.load(f)
    for name, (x0, y0, x1, y1) in jobs:
        box = (max(0, x0 - args.pad), max(0, y0 - args.pad),
               min(W, x1 + args.pad), min(H, y1 + args.pad))
        if box[2] <= box[0] or box[3] <= box[1]:
            print(f"skip {name}: empty box {box} for {W}x{H} image")
            continue
        fname = name + ".jpg"
        im.crop(box).convert("RGB").save(
            os.path.join(args.out_dir, fname), quality=95)
        overlap = bands_overlapped(meta, x0, y0, x1, y1)
        entries.append({"name": name, "file": fname,
                        "box_full_res": list(box),
                        "requested": [x0, y0, x1, y1],
                        "bands_overlapped": overlap,
                        "pad": args.pad, "deskew_deg": angle,
                        "image_size": [W, H]})
        print(f"wrote {os.path.join(args.out_dir, fname)} box={box} "
              f"bands_overlapped={overlap}")
    with open(manifest, "w") as f:
        json.dump(entries, f, indent=1)


if __name__ == "__main__":
    main()

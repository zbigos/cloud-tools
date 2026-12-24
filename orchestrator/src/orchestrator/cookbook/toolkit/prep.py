#!/usr/bin/env python3
"""Prepare a handwritten recipe scan for transcription subagents.

Downsample-first design: scans are absurd resolution (70-143 MP for an A4
page, <=40 lines). The main transcription subagent works from ONE
downsampled page image; full-resolution horizontal bands are produced for a
second pass only on lines flagged uncertain / gave_up.

Usage:
    python3 -I prep.py <scan.png> [--work-width 2200] [--band-height 1300]
                            [--band-overlap 200] [--no-deskew] [--outdir DIR]

Outputs (default DIR = work/<stem>):
    page.jpg            full page, width=work_width, contrast-enhanced
    top.jpg, bottom.jpg halves at work_width, 10% overlap
    bands_view/band_XX.jpg  horizontal bands covering the ink bounding box,
                        overlapping, scaled to --band-display-width
    meta.json           dimensions, deskew angle, ink bbox, band geometry,
                        and per-line y0/y1 (x0/x1) detected from ink rows

Stdlib + Pillow + numpy only. Never prints image content.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps

# python -I puts neither this folder nor the CWD on sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prep_image import add_position_strip, contrast_stretch, load_gray, straighten
from prep_layout import Band, PageMeta, deskew_angle, detect_lines, ink_bbox

Image.MAX_IMAGE_PIXELS = None  # scans exceed the decompression-bomb limit


def main() -> None:
    """Straighten the scan, cut it into views and write meta.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--work-width", type=int, default=2200)
    ap.add_argument("--band-height", type=int, default=1300,
                    help="full-res band height in px (~5 lines)")
    ap.add_argument("--band-overlap", type=int, default=200,
                    help="band overlap in px")
    ap.add_argument("--band-display-width", type=int, default=3500,
                    help="width of the bands_view/ downsampled bands")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.scan))[0]
    outdir = args.outdir or os.path.join("work", stem)
    os.makedirs(outdir, exist_ok=True)

    # --- deskew decision on a small proxy ---
    angle = 0.0
    if not args.no_deskew:
        small = load_gray(args.scan, 800)
        angle = deskew_angle(small)
        print(f"[{stem}] deskew angle: {angle:+.2f} deg")

    # --- full-res load (once), rotate if needed, enhance ---
    with Image.open(args.scan) as src:
        im = ImageOps.exif_transpose(src).convert("L")
        if abs(angle) > 0.3:
            im = straighten(im, angle)
        # Contrast-stretch the full-res image once: faint diacritic dots
        # (ż, ą, ó) survive better than in a raw grayscale scan.
        im = contrast_stretch(im)
        W, H = im.size
        print(f"[{stem}] full-res: {W}x{H}")

        # Ink bbox in full-res coords, from a 1200px proxy of the final image.
        proxy = im.resize((1200, round(H * 1200 / W)), Image.Resampling.LANCZOS)
        proxy_arr = np.asarray(proxy)
        bt, bl, bb, br = ink_bbox(proxy_arr)
        scale = W / 1200
        bbox = (int(bl * scale), int(bt * scale),
                int(br * scale), int(bb * scale))
        print(f"[{stem}] ink bbox (full-res): {bbox}")

        # --- downsampled working page ---
        # page.jpg carries the full 0->255 position strip as the
        # reference scale for the band views' shades.
        work = contrast_stretch(
            im.resize((args.work_width, round(H * args.work_width / W)),
                      Image.Resampling.LANCZOS))
        add_position_strip(work, 0, H, H).convert("RGB").save(
            os.path.join(outdir, "page.jpg"), quality=90)
        hh = work.height // 2
        ov = int(hh * 0.10)
        work.crop((0, 0, work.width, hh + ov)).convert("RGB").save(
            os.path.join(outdir, "top.jpg"), quality=90)
        work.crop((0, hh - ov, work.width, work.height)).convert("RGB").save(
            os.path.join(outdir, "bottom.jpg"), quality=90)
        print(f"[{stem}] page.jpg {work.width}x{work.height} written")

        # --- band views over the ink bbox ---
        # Downsampled full-width horizontal bands (bands_view/) showing
        # 2-3 complete lines each — the primary reading material (beat
        # square tiles in run 1). No full-res band copies are written:
        # 1:1 detail work goes through crop.py on the original
        # PNG, using the y0/y1 geometry recorded in meta.json. This
        # keeps prep output at ~5 MB per scan instead of ~35 MB.
        view_dir = os.path.join(outdir, "bands_view")
        os.makedirs(view_dir, exist_ok=True)
        top, bottom = bbox[1], bbox[3]
        band_h = args.band_height
        ov_h = args.band_overlap
        bands: list[Band] = []
        y = top
        i = 0
        while y < bottom:
            y2 = min(bottom, y + band_h + ov_h)
            # Absorb a too-short tail into the previous band instead of
            # emitting a sliver band.
            if y2 - y < band_h // 2 and bands:
                last = bands[-1]
                last["y1"] = y2
                last["height"] = y2 - last["y0"]
                vpath = os.path.join(view_dir,
                                     os.path.basename(last["view_file"]))
                add_position_strip(
                    im.crop((0, last["y0"], W, y2)).resize(
                        (args.band_display_width,
                         round((y2 - last["y0"]) * args.band_display_width / W)),
                        Image.Resampling.LANCZOS),
                    last["y0"], y2, H).convert("RGB").save(vpath, quality=90)
                print(f"[{stem}] tail absorbed into {last['view_file']} "
                      f"y={last['y0']}..{y2}")
                break
            vpath = os.path.join(view_dir, f"band_{i:02d}.jpg")
            add_position_strip(
                im.crop((0, y, W, y2)).resize(
                    (args.band_display_width,
                     round((y2 - y) * args.band_display_width / W)),
                    Image.Resampling.LANCZOS),
                y, y2, H).convert("RGB").save(vpath, quality=90)
            bands.append({"view_file": f"bands_view/band_{i:02d}.jpg",
                          "y0": y, "y1": y2, "height": y2 - y})
            print(f"[{stem}] {vpath}  y={y}..{y2}")
            y += band_h - ov_h
            i += 1

    # Per-line geometry: detected on the 1200px proxy *after* the band
    # loop above, so each line can name its best-overlapping band.
    # Agents previously had to guess line y-ranges from band views --
    # with lines in meta.json, `crop {"line": k}` is exact.
    lines = detect_lines(proxy_arr, scale, bands)
    if lines:
        print(f"[{stem}] detected {len(lines)} text lines")

    meta: PageMeta = {
        "scan": os.path.basename(args.scan),
        "full_res": [W, H],
        "deskew_deg": angle,
        "ink_bbox_full_res": list(bbox),
        "work_width": args.work_width,
        "page_jpg": "page.jpg",
        "halves": ["top.jpg", "bottom.jpg"],
        "bands": bands,
    }
    if lines:
        meta["lines"] = lines
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{stem}] meta.json written -> {outdir}/")


if __name__ == "__main__":
    main()

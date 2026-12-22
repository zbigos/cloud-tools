#!/usr/bin/env python3
"""Prepare a handwritten recipe scan for transcription subagents.

Downsample-first design: scans are absurd resolution (70-143 MP for an A4
page, <=40 lines). The main transcription subagent works from ONE
downsampled page image; full-resolution horizontal bands are produced for a
second pass only on lines flagged uncertain / gave_up.

Usage:
    python3 -I tools/prep.py <scan.png> [--work-width 2200] [--bands 8]
                                       [--no-deskew] [--outdir DIR]

Outputs (default DIR = work/<stem>):
    page.jpg            full page, width=work_width, contrast-enhanced
    top.jpg, bottom.jpg halves at work_width, 10% overlap
    bands/band_XX.jpg   full-res horizontal bands (~page_height/bands tall,
                        20% overlap) covering the ink bounding box
    meta.json           dimensions, deskew angle, ink bbox, band geometry,
                        and per-line y0/y1 (x0/x1) detected from ink rows

Stdlib + Pillow + numpy only. Never prints image content.
"""
import argparse, json, math, os, sys
import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None  # scans exceed the decompression-bomb limit


def load_gray(path, width):
    """Load as grayscale downscaled to `width` px (for profile analysis)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        if im.width != width:
            im = im.resize((width, round(im.height * width / im.width)),
                           Image.LANCZOS)
        return np.asarray(im)


def deskew_angle(gray_small, search=(-3.0, 3.0), step=0.25):
    """Angle (degrees, clockwise-positive) maximizing row-projection variance."""
    ink = (gray_small < 200).astype(np.float32)
    best, best_score = 0.0, -1.0
    angles = np.arange(search[0], search[1] + 1e-9, step)
    h, w = ink.shape
    cy, cx = h / 2, w / 2
    for deg in angles:
        th = math.radians(deg)
        # Sample ink along rows rotated by `deg` via bilinear-free nearest map.
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        xr = cx + math.cos(th) * (xs - cx) + math.sin(th) * (ys - cy)
        yr = cy - math.sin(th) * (xs - cx) + math.cos(th) * (ys - cy)
        xi = np.clip(np.round(xr).astype(int), 0, w - 1)
        yi = np.clip(np.round(yr).astype(int), 0, h - 1)
        score = float(np.var(ink[yi, xi].sum(axis=1)))
        if score > best_score:
            best, best_score = float(deg), score
    return best


def contrast_stretch(gray_img, lo_pct=1.0, hi_pct=99.0):
    arr = np.asarray(gray_img, dtype=np.float32)
    lo, hi = np.percentile(arr, [lo_pct, hi_pct])
    if hi <= lo:
        return gray_img
    out = np.clip((arr - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def add_position_strip(img, y0_full, y1_full, H, strip_w=16):
    """Prepend a vertical grayscale strip encoding absolute page position.

    Row brightness = 255 * (full-res y / H): black at the page top,
    white at the bottom. The strip is generated for the full page and
    then sliced to the band, so a band's shade tells where it sits in
    the page at a glance — without any text for a vision model to
    misread or accidentally transcribe into the recipe. The strip is
    prepended, never overlaid, so no handwriting is covered.
    """
    import numpy as np
    h = img.height
    ys = y0_full + np.linspace(0, max(y1_full - y0_full, 1), h)
    strip = np.clip(np.round(255.0 * ys / H), 0, 255).astype(np.uint8)
    strip_img = Image.fromarray(
        np.repeat(strip[:, None], strip_w, axis=1), mode="L")
    out = Image.new("L", (img.width + strip_w, h))
    out.paste(strip_img, (0, 0))
    out.paste(img, (strip_w, 0))
    return out


def ink_bbox(gray_small, min_density=0.004):
    """(top, left, bottom, right) of ink region in the small image's coords."""
    ink = gray_small < 200
    row_d = ink.mean(axis=1)
    col_d = ink.mean(axis=0)
    rows = np.where(row_d > min_density)[0]
    cols = np.where(col_d > min_density)[0]
    if len(rows) == 0 or len(cols) == 0:
        return (0, 0, gray_small.shape[0], gray_small.shape[1])
    return (int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1)


def detect_lines(gray_small, scale, bands):
    """Text-line geometry from a downscaled (1200px) proxy of the deskewed page.

    Groups ink rows into lines by vertical gaps, then maps each group
    back to full-res coordinates. ``bands`` is the already-computed band
    list; each line records the band with the greatest overlap so a
    ``crop {"line": k}`` never needs a guessed y-range. Returns [] when
    no plausible lines are found (meta.json then simply omits them).

    Cursive lines have ascenders/descenders, so a row counts as ink if
    any appreciable ink is present; short gaps (within a line's
    ascender/descender span) are merged, and slivers too short to be a
    line are dropped.
    """
    ink = gray_small < 200
    ink_rows = np.where(ink.mean(axis=1) > 0.0015)[0]
    if len(ink_rows) == 0:
        return []
    groups = [[int(ink_rows[0])]]
    for r in ink_rows[1:]:
        r = int(r)
        if r - groups[-1][-1] <= 6:  # within-line gap (proxy px)
            groups[-1].append(r)
        else:
            groups.append([r])
    lines = []
    for group in groups:
        if len(group) < 3:
            continue
        y0 = int(round(group[0] * scale))
        y1 = int(round((group[-1] + 1) * scale))
        cols = np.where(ink[group[0]:group[-1] + 1].any(axis=0))[0]
        if len(cols):
            x0 = int(round(int(cols[0]) * scale))
            x1 = int(round((int(cols[-1]) + 1) * scale))
        else:
            x0, x1 = 0, int(round(gray_small.shape[1] * scale))
        band = None
        best = 0
        for i, b in enumerate(bands):
            overlap = max(0, min(y1, b["y1"]) - max(y0, b["y0"]))
            if overlap > best:
                band, best = i, overlap
        lines.append({"index": len(lines), "y0": y0, "y1": y1,
                      "x0": x0, "x1": x1, "band": band})
    return lines


def main():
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
    with Image.open(args.scan) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        if abs(angle) > 0.3:
            im = im.rotate(angle, resample=Image.BICUBIC, expand=False)
        # Contrast-stretch the full-res image once: faint diacritic dots
        # (ż, ą, ó) survive better than in a raw grayscale scan.
        im = contrast_stretch(im)
        W, H = im.size
        print(f"[{stem}] full-res: {W}x{H}")

        # Ink bbox in full-res coords, from a 1200px proxy of the final image.
        proxy = im.resize((1200, round(H * 1200 / W)), Image.LANCZOS)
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
                      Image.LANCZOS))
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
        # 1:1 detail work goes through tools/crop.py on the original
        # PNG, using the y0/y1 geometry recorded in meta.json. This
        # keeps prep output at ~5 MB per scan instead of ~35 MB.
        view_dir = os.path.join(outdir, "bands_view")
        os.makedirs(view_dir, exist_ok=True)
        top, bottom = bbox[1], bbox[3]
        band_h = args.band_height
        ov_h = args.band_overlap
        bands = []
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
                        Image.LANCZOS),
                    last["y0"], y2, H).convert("RGB").save(vpath, quality=90)
                print(f"[{stem}] tail absorbed into {last['view_file']} "
                      f"y={last['y0']}..{y2}")
                break
            vpath = os.path.join(view_dir, f"band_{i:02d}.jpg")
            add_position_strip(
                im.crop((0, y, W, y2)).resize(
                    (args.band_display_width,
                     round((y2 - y) * args.band_display_width / W)),
                    Image.LANCZOS),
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

    meta = {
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

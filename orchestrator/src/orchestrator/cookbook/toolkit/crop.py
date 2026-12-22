#!/usr/bin/env python3
"""Crop a 1:1 detail region from a scan, in deskewed full-res coords.

Coordinates are in the same frame as work/<stem>/meta.json band y0/y1
(the deskewed, contrast-stretched full-res image). The scan is re-deskewed
using meta.json's deskew_deg, then cropped at native resolution and saved
as JPEG q95. Every crop is appended to <out-dir>/manifest.json so rounds
of crops are auditable.

Usage:
    python3 -I tools/crop.py <scan.png> x0 y0 x1 y1 \
        --out-dir work/<stem>/crops --name line20_word2

    python3 -I tools/crop.py <scan.png> --out-dir work/<stem>/crops \
        --spec line01:0:500:6600:1000 --spec line02:0:1100:6600:1600 ...

    python3 -I tools/crop.py <scan.png> --out-dir work/<stem>/crops \
        --band 3 --name band03_full

    python3 -I tools/crop.py <scan.png> --out-dir work/<stem>/crops \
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
import argparse, json, os
import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None


def load_deskewed(scan, stem, angle):
    """Deskewed + contrast-stretched grayscale, cached per scan.

    Loading, rotating and percentile-stretching a 70-143 MP scan costs
    ~10-15 s per crop.py invocation. The result is cached as a raw
    uint8 .npy under work/<stem>/.cache/, keyed on source size/mtime
    and deskew angle, so repeat crops load in well under a second.
    Returns (PIL Image, W, H).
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
                    im = Image.fromarray(np.load(npy))
                    return im, *im.size
        except Exception:
            pass  # corrupt/stale cache: fall through and rebuild
    with Image.open(scan) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        if abs(angle) > 0.3:
            im = im.rotate(angle, resample=Image.BICUBIC, expand=False)
        im = contrast_stretch(im)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(npy, np.asarray(im))
    with open(meta_path, "w") as f:
        json.dump(key, f)
    print(f"cache built: {npy}")
    return im, *im.size


def contrast_stretch(gray_img, lo_pct=1.0, hi_pct=99.0):
    import numpy as np
    arr = np.asarray(gray_img, dtype=np.float32)
    lo, hi = np.percentile(arr, [lo_pct, hi_pct])
    if hi <= lo:
        return gray_img
    return Image.fromarray(
        np.clip((arr - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8),
        mode="L")


def parse_spec(spec):
    name, *coords = spec.split(":")
    if len(coords) != 4:
        raise SystemExit(f"--spec must be NAME:X0:Y0:X1:Y1, got {spec!r}")
    return name, tuple(int(c) for c in coords)


def parse_band_spec(spec):
    name, idx = spec.split(":")
    return name, int(idx)


def main():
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
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.scan))[0]
    meta_path = os.path.join("work", stem, "meta.json")
    angle = 0.0
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
            angle = meta.get("deskew_deg", 0.0)

    def band_job(name, idx):
        bands = meta.get("bands", [])
        if not 0 <= idx < len(bands):
            raise SystemExit(f"--band {idx}: meta.json has {len(bands)} bands")
        b = bands[idx]
        return name, (0, b["y0"], 10 ** 9, b["y1"])  # x1 clamped to W below

    if args.band_spec:
        jobs = [band_job(*parse_band_spec(s)) for s in args.band_spec]
    elif args.band is not None:
        jobs = [band_job(args.name or f"band_{args.band:02d}_full",
                         args.band)]
    elif args.spec:
        jobs = [parse_spec(s) for s in args.spec]
    elif len(args.coords) == 4:
        x0, y0, x1, y1 = args.coords
        jobs = [(args.name or f"crop_{x0}_{y0}_{x1}_{y1}",
                 (x0, y0, x1, y1))]
    else:
        ap.error("give 4 positional coords, --spec, --band, or --band-spec")

    os.makedirs(args.out_dir, exist_ok=True)
    im, W, H = load_deskewed(args.scan, stem, angle)
    manifest = os.path.join(args.out_dir, "manifest.json")
    entries = []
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
        entries.append({"name": name, "file": fname,
                        "box_full_res": list(box),
                        "requested": [x0, y0, x1, y1],
                        "pad": args.pad, "deskew_deg": angle,
                        "image_size": [W, H]})
        print(f"wrote {os.path.join(args.out_dir, fname)} box={box}")
    with open(manifest, "w") as f:
        json.dump(entries, f, indent=1)


if __name__ == "__main__":
    main()

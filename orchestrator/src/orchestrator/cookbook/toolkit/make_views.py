#!/usr/bin/env python3
"""Build Ramki (_boxes) and Pewność (_certainty) overlay images for a page.

Usage (venv python — needs cv2/scipy):
    .venv/bin/python -I make_views.py <scan.png> <transcription.json>
        [--out-dir pages] [--width 2000] [--lines-json work/<stem>/lines.json]

Line segmentation uses the segmenter/ folder next to this script. Word
segmentation uses segmenter/words.py.

- <stem>_boxes.jpg: red rectangle around every segmented word
  (falls back to line quads where word segmentation finds nothing).
- <stem>_certainty.jpg: translucent fill per word by status
  (certain green / uncertain yellow / gave_up red, alpha 0.35).
  If detected line count != transcription line count, certainty falls
  back to line-level fills (worst status of the proportionally mapped
  transcription line).

Transcription JSON must be in schema.json format. The generator
derives view filenames from scan.src, so the three images must share a
stem and live in the same directory as the generated HTML.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import TYPE_CHECKING, NamedTuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "segmenter"))

import cv2
import numpy as np

import deskew as deskew_mod
import segment as segment_mod
import words as words_mod

if TYPE_CHECKING:
    from shapes import PageSegmentation
    from transcription import Line, Status, Transcription

CERT_FILL: dict[Status, tuple[int, int, int]] = {
    "certain": (60, 160, 30), "uncertain": (30, 200, 235),
    "gave_up": (40, 40, 220)}  # green, yellow, red: BGR, as cv2 reads/writes
RANK: dict[Status, int] = {"certain": 0, "uncertain": 1, "gave_up": 2}


class LineRef(NamedTuple):
    """A transcription line and the indices that lead to it."""
    recipe: int
    section: int
    line_index: int
    line: Line


def flatten_lines(data: Transcription) -> list[LineRef]:
    """All transcription lines in reading order (recipes->sections->lines)."""
    out: list[LineRef] = []
    for ri, recipe in enumerate(data["recipes"]):
        for si, section in enumerate(recipe["sections"]):
            for li, line in enumerate(section["lines"]):
                out.append(LineRef(ri, si, li, line))
    return out


def main() -> None:
    """Segment the page and write both overlays."""
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("transcription")
    ap.add_argument("--out-dir", default="pages")
    ap.add_argument("--width", type=int, default=2000)
    ap.add_argument("--lines-json", default=None,
                    help="reuse a previously written lines.json "
                         "(still re-runs word segmentation)")
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.scan))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.transcription, encoding="utf-8") as f:
        data = json.load(f)
    tlines = flatten_lines(data)

    # --- line segmentation ---
    if args.lines_json and os.path.exists(args.lines_json):
        with open(args.lines_json) as f:
            result: PageSegmentation = json.load(f)
        print(f"reusing {args.lines_json}: {len(result['lines'])} lines")
    else:
        result, _mask = segment_mod.run_bands(args.scan, width=args.width)
        lj = os.path.join("work", stem, "lines.json")
        os.makedirs(os.path.dirname(lj), exist_ok=True)
        with open(lj, "w") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)
        print(f"segmented {len(result['lines'])} lines -> {lj}")

    # --- deskewed mask for word segmentation ---
    mask, scale, method, _rot90, angle, total, _orig = \
        segment_mod._deskew_mask(args.scan, result["working_width"], 8.0)
    inv_total = cv2.invertAffineTransform(total)
    print(f"deskew: {angle:.3f} deg, ink={method}, mask {mask.shape}")

    # --- word boxes per detected line, mapped to original coords ---
    word_boxes_orig: list[list[list[int]]] = []  # per detected line: list of [x0,y0,x1,y1]
    for ln in result["lines"]:
        x0, y0, x1, y1 = ln["bbox_deskewed"]
        boxes = words_mod.segment_words(mask, x0, y0, x1, y1)
        orig = []
        for box in boxes:
            corners = np.array([[box["x0"], box["y0"]], [box["x1"], box["y0"]],
                                [box["x1"], box["y1"]], [box["x0"], box["y1"]]],
                               dtype=float)
            mapped = deskew_mod.map_points(corners, inv_total) / scale
            orig.append([int(round(v)) for v in
                         (mapped[:, 0].min(), mapped[:, 1].min(),
                          mapped[:, 0].max(), mapped[:, 1].max())])
        word_boxes_orig.append(orig)
    print(f"word boxes: {sum(len(b) for b in word_boxes_orig)} "
          f"across {len(word_boxes_orig)} lines")

    # --- base image at --width ---
    img = cv2.imread(args.scan, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {args.scan}")
    scale_out = args.width / img.shape[1]
    base = cv2.resize(img, (args.width,
                            int(round(img.shape[0] * scale_out))),
                      interpolation=cv2.INTER_AREA)

    def sc(box: list[int]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = (int(round(v * scale_out)) for v in box)
        return x0, y0, x1, y1

    # --- Ramki: word boxes (line quads where word seg found nothing) ---
    boxes_img = base.copy()
    for ln, wb in zip(result["lines"], word_boxes_orig):
        if wb:
            for b in wb:
                x0, y0, x1, y1 = sc(b)
                cv2.rectangle(boxes_img, (x0, y0), (x1, y1), (0, 0, 230), 2)
        else:
            quad = np.array(ln["quad_original"], dtype=np.float32) * scale_out
            cv2.polylines(boxes_img, [quad.astype(np.int32)], True,
                          (0, 0, 230), 3)
    cv2.imwrite(os.path.join(args.out_dir, stem + "_boxes.jpg"), boxes_img)
    print(f"wrote {stem}_boxes.jpg")

    # --- Pewność ---
    cert_img = base.copy()
    overlay = np.zeros_like(base)
    word_level = len(tlines) == len(result["lines"])
    if word_level:
        for (_ri, _si, _li, line), wb, ln in zip(
                tlines, word_boxes_orig, result["lines"]):
            words = line["words"]
            if len(wb) == len(words):
                for b, w in zip(wb, words):
                    x0, y0, x1, y1 = sc(b)
                    cv2.rectangle(overlay, (x0, y0), (x1, y1),
                                  CERT_FILL[w["status"]], -1)
            else:  # word-count mismatch: fill whole line by worst status
                worst = max((w["status"] for w in words), key=RANK.__getitem__)
                quad = (np.array(ln["quad_original"], dtype=np.float32)
                        * scale_out).astype(np.int32)
                cv2.fillPoly(overlay, [quad], CERT_FILL[worst])
    else:
        print(f"line count mismatch (detected {len(result['lines'])} vs "
              f"transcribed {len(tlines)}): line-level certainty")
        for i, ln in enumerate(result["lines"]):
            j = min(len(tlines) - 1, int(round(
                i * (len(tlines) - 1) / max(1, len(result["lines"]) - 1))))
            worst = max((w["status"] for w in tlines[j].line["words"]),
                        key=RANK.__getitem__)
            quad = (np.array(ln["quad_original"], dtype=np.float32)
                    * scale_out).astype(np.int32)
            cv2.fillPoly(overlay, [quad], CERT_FILL[worst])
    cert_img = cv2.addWeighted(overlay, 0.35, cert_img, 0.65, 0)
    cv2.imwrite(os.path.join(args.out_dir, stem + "_certainty.jpg"), cert_img)
    print(f"wrote {stem}_certainty.jpg "
          f"({'word-level' if word_level else 'line-level'})")


if __name__ == "__main__":
    main()

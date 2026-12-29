#!/usr/bin/env python3
"""Apply a resolution pass (the output of prompts/resolve_prompt.md) to a
transcription JSON, in place or to a new file.

Usage:
    python3 -I apply_resolutions.py <transcription.json> \
        <resolutions.json> [-o OUT.json]

Actions:
  promote  uncertain -> certain, text = chosen candidate, candidates dropped
  reorder  stay uncertain, candidates reordered, text = new candidates[0]
Exits non-zero on any resolution that targets a non-uncertain word, an
out-of-range index, or a candidate not in the original list.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transcription import Transcription


def main() -> None:
    """Apply all resolutions, or none if any of them is wrong."""
    ap = argparse.ArgumentParser()
    ap.add_argument("transcription")
    ap.add_argument("resolutions")
    ap.add_argument("-o", default=None)
    args = ap.parse_args()

    with open(args.transcription, encoding="utf-8") as f:
        data: Transcription = json.load(f)
    with open(args.resolutions, encoding="utf-8") as f:
        doc = json.load(f)
    res = doc.get("resolutions", [])

    applied = 0
    errors: list[str] = []
    for r in res:
        try:
            word = (data["recipes"][r["recipe"]]["sections"][r["section"]]
                    ["lines"][r["line"]]["words"][r["word_index"]])
        except (KeyError, IndexError, TypeError):
            errors.append(f"{r}: bad index"); continue
        if word.get("status") != "uncertain":
            errors.append(f"{r}: word is {word.get('status')!r}, not "
                          f"uncertain: {word!r}"); continue
        orig = word.get("candidates", [])
        if r["action"] == "promote":
            if r.get("text") not in orig:
                errors.append(f"{r}: {r.get('text')!r} not in original "
                              f"candidates {orig}"); continue
            word["text"] = r["text"]
            word["status"] = "certain"
            word.pop("candidates", None)
            applied += 1
        elif r["action"] == "reorder":
            new = r.get("candidates", [])
            if sorted(new) != sorted(orig) or len(new) != 3:
                errors.append(f"{r}: reorder must be a permutation of "
                              f"{orig}, got {new}"); continue
            word["candidates"] = new
            word["text"] = new[0]
            applied += 1
        else:
            errors.append(f"{r}: unknown action {r['action']!r}")
    print(f"applied {applied}/{len(res)} resolutions"
          + (f", {len(errors)} ERRORS" if errors else ""))
    for e in errors:
        print(f"  - {e}")
    if errors:
        sys.exit(1)
    out = args.o or args.transcription
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"wrote {out}")
    contradictions = doc.get("contradictions", [])
    if contradictions:
        sidecar = out + ".contradictions.json"
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump(contradictions, f, ensure_ascii=False, indent=2)
        print(f"wrote {len(contradictions)} contradiction(s) -> {sidecar}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Validate a transcription JSON against the project acceptance bar.

Input is the schema.json format consumed by make_page.py:
recipes[] -> sections[] -> lines[] -> words[{text, status, candidates,
underlined}]. Statuses: certain / uncertain / gave_up.

Usage: python3 -I validate.py <transcription.json> [--strict]
                                 [--promotions <promotions.json>]

Project bar (stricter than schema.json where noted):
  uncertain words must have exactly 3 candidates (schema allows 1-3).
Exits 1 on structural errors. --strict additionally gates on the HARD
bar (>=90% certain, <=5% uncertain, <=5% gave_up). The ~95% certain
figure is an aim only and is never gated on: subagents must not promote
uncertain words to certain just to pass a number.

--promotions additionally cross-checks a promotion log against the
transcription: every entry's indices must resolve to a word, its text
must match that word, and it must cite a crop file plus a reason. The
runtime's validate tool goes further and checks the cited crop is in a
crop manifest and was actually read.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transcription import Transcription

VALID = {"certain", "uncertain", "gave_up"}
PROMOTION_KEYS = ("recipe", "section", "line", "word_index", "text", "reason", "crop")
DIACRITICS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")


def check_promotions(data: Transcription, prom_path: str) -> list[str]:
    """Promotion-log errors: indices, text, crop citation, reason."""
    errors: list[str] = []
    try:
        with open(prom_path, encoding="utf-8") as f:
            prom_data = json.load(f)
    except Exception as e:
        return [f"promotions file unreadable: {e}"]
    entries = prom_data.get("promotions") if isinstance(prom_data, dict) \
        else prom_data
    if not isinstance(entries, list):
        return ["promotions must be a list or {'promotions': [...]}"]
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"promotion {i}: not an object: {entry!r}")
            continue
        missing = [key for key in PROMOTION_KEYS[:4] if key not in entry]
        if missing:
            errors.append(f"promotion {i}: missing {', '.join(missing)}")
            continue
        try:
            word = (data["recipes"][entry["recipe"]]
                    ["sections"][entry["section"]]
                    ["lines"][entry["line"]]["words"][entry["word_index"]])
        except (KeyError, IndexError, TypeError):
            errors.append(f"promotion {i}: bad indices {entry!r}")
            continue
        if entry.get("text") and word.get("text") != entry["text"]:
            errors.append(
                f"promotion {i}: text {entry['text']!r} != word at "
                f"recipes[{entry['recipe']}].sections[{entry['section']}]"
                f".lines[{entry['line']}].words[{entry['word_index']}] "
                f"{word.get('text')!r}")
        if not entry.get("crop"):
            errors.append(f"promotion {i}: no 'crop' cited")
        if not entry.get("reason"):
            errors.append(f"promotion {i}: no 'reason' given")
    return errors


def main() -> None:
    """Print the report. Exits 1 on errors, and with ``--strict`` also below the hard bar."""
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--promotions", default=None,
                    help="promotion log to cross-check against this file")
    args = ap.parse_args()

    with open(args.path, encoding="utf-8") as f:
        data = json.load(f)
    errors: list[str] = []
    if not isinstance(data.get("recipes"), list) or not data["recipes"]:
        errors.append("missing/empty 'recipes'")

    counts = {"certain": 0, "uncertain": 0, "gave_up": 0}
    underlines, diacritics, words_seen = 0, False, 0
    for ri, recipe in enumerate(data.get("recipes", [])):
        for si, section in enumerate(recipe.get("sections", [])):
            for li, line in enumerate(section.get("lines", [])):
                where = f"recipes[{ri}].sections[{si}].lines[{li}]"
                words = line.get("words")
                if not isinstance(words, list) or not words:
                    errors.append(f"{where}: missing/empty 'words'")
                    continue
                for wi, w in enumerate(words):
                    here = f"{where}.words[{wi}]"
                    if not isinstance(w, dict):
                        errors.append(f"{here}: word is not an object: {w!r}")
                        continue
                    text, status = w.get("text"), w.get("status")
                    if not isinstance(text, str) or not text.strip():
                        errors.append(f"{here}: empty/missing 'text': {w!r}")
                    if status not in VALID:
                        errors.append(f"{here}: bad status {status!r} for {text!r}")
                        continue
                    counts[status] += 1
                    if status == "uncertain":
                        c = w.get("candidates")
                        if not (isinstance(c, list) and len(c) == 3
                                and all(isinstance(x, str) and x.strip()
                                        for x in c)):
                            errors.append(
                                f"{here}: uncertain {text!r} needs exactly 3 "
                                f"candidate strings, got {c!r}")
                        elif len(set(c)) != 3:
                            errors.append(
                                f"{here}: uncertain {text!r} candidates must be "
                                f"3 distinct readings, got {c!r}")
                        elif c and c[0] != text:
                            errors.append(
                                f"{here}: uncertain {text!r} should equal "
                                f"candidates[0] {c[0]!r}")
                    if not isinstance(w.get("underlined", False), bool):
                        errors.append(f"{here}: 'underlined' must be bool "
                                      f"for {text!r}")
                    if w.get("underlined"):
                        underlines += 1
                    if isinstance(text, str) and DIACRITICS & set(text):
                        diacritics = True
                words_seen += len(words)

    total = sum(counts.values()) or 1
    pct = {k: 100.0 * v / total for k, v in counts.items()}
    print(f"{args.path}")
    print(f"  words: {words_seen} total | certain {counts['certain']} "
          f"({pct['certain']:.1f}%) | uncertain {counts['uncertain']} "
          f"({pct['uncertain']:.1f}%) | gave_up {counts['gave_up']} "
          f"({pct['gave_up']:.1f}%)")
    print(f"  underlined words: {underlines} | Polish diacritics present: "
          f"{diacritics}")
    if underlines == 0:
        print("  WARNING: no underlined words — grandma underlined some; "
              "verify underlines were checked")
    if not diacritics:
        print("  WARNING: no Polish diacritics anywhere — verify spelling")
    # Hard acceptance bar (structural --strict gate). The 95% certain
    # figure is an AIM only: never promote uncertain words to certain
    # just to reach it — an honest uncertain with 3 candidates beats a
    # guessed "certain".
    thresholds_ok = pct["certain"] >= 90 and pct["uncertain"] <= 5 \
        and pct["gave_up"] <= 5
    print(f"  thresholds (>=90 / <=5 / <=5): "
          f"{'PASS' if thresholds_ok else 'MISS'}")
    if pct["certain"] < 95:
        print(f"  AIM: certain is {pct['certain']:.1f}% (aim ~95%); "
              f"below aim is acceptable if the uncertain words are honest")
    if errors:
        print(f"  STRUCTURAL ERRORS ({len(errors)}):")
        for e in errors[:40]:
            print(f"    - {e}")
    else:
        print("  structural checks: PASS")
    if args.promotions:
        prom_errors = check_promotions(data, args.promotions)
        if prom_errors:
            print(f"  PROMOTION LOG ERRORS ({len(prom_errors)}):")
            for e in prom_errors[:40]:
                print(f"    - {e}")
            print(f"    every entry needs these keys: {', '.join(PROMOTION_KEYS)}. The first "
                  "four are positions in the transcription, counted from 0")
            errors.extend(prom_errors)
        else:
            print("  promotion log: PASS")
    if errors or (args.strict and not thresholds_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()

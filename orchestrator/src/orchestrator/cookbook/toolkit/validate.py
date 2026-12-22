#!/usr/bin/env python3
"""Validate a transcription JSON against the project acceptance bar.

Input is the tools/schema.json format consumed by tools/make_page.py:
recipes[] -> sections[] -> lines[] -> words[{text, status, candidates,
underlined}]. Statuses: certain / uncertain / gave_up.

Usage: python3 -I tools/validate.py <transcription.json> [--strict]

Project bar (stricter than schema.json where noted):
  uncertain words must have exactly 3 candidates (schema allows 1-3).
Exits 1 on structural errors. --strict additionally gates on the HARD
bar (>=90% certain, <=5% uncertain, <=5% gave_up). The ~95% certain
figure is an aim only and is never gated on: subagents must not promote
uncertain words to certain just to pass a number.
"""
import argparse, json, sys

VALID = {"certain", "uncertain", "gave_up"}
DIACRITICS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    with open(args.path, encoding="utf-8") as f:
        data = json.load(f)
    errors = []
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
    if errors or (args.strict and not thresholds_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()

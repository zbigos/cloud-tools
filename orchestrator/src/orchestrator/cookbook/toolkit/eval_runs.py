#!/usr/bin/env python3
"""Compare two transcriptions (tools/schema.json format) of the same page.

Usage: python3 -I tools/eval_runs.py A.json B.json [--show-agree]

Aligns recipes/sections/lines by index (both runs must have the same
line structure; reports when they don't). For each aligned word pair
reports text agreement (case/diacritic-sensitive) and status changes,
and lists every disagreement. Intended for comparing runs of the same
page (e.g. high vs medium effort), not for scoring against ground truth.
"""
import argparse, json


def lines_of(data):
    out = []
    for ri, r in enumerate(data["recipes"]):
        for si, s in enumerate(r["sections"]):
            for li, l in enumerate(s["lines"]):
                out.append((f"recipes[{ri}].{s['heading']}[{li}]", l))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--show-agree", action="store_true")
    args = ap.parse_args()
    with open(args.a, encoding="utf-8") as f:
        A = lines_of(json.load(f))
    with open(args.b, encoding="utf-8") as f:
        B = lines_of(json.load(f))

    print(f"A: {args.a} ({len(A)} lines)")
    print(f"B: {args.b} ({len(B)} lines)")
    if len(A) != len(B):
        print(f"  LINE COUNT MISMATCH: {len(A)} vs {len(B)} — "
              f"comparing first {min(len(A), len(B))} pairs")

    total = agree_text = agree_status = 0
    diffs = []
    for (loc, la), (_loc, lb) in zip(A, B):
        wa, wb = la["words"], lb["words"]
        if len(wa) != len(wb):
            diffs.append(f"{loc}: WORD COUNT {len(wa)} vs {len(wb)} "
                         f"— {la['words']}  ||  {lb['words']}")
            total += max(len(wa), len(wb))
            continue
        for i, (x, y) in enumerate(zip(wa, wb)):
            total += 1
            if x["text"] == y["text"]:
                agree_text += 1
                if args.show_agree:
                    print(f"  agree {loc}.{i}: {x['text']} "
                          f"({x['status']}/{y['status']})")
            else:
                diffs.append(f"{loc}.{i}: A={x['text']!r} ({x['status']}) "
                             f"vs B={y['text']!r} ({y['status']})")
            if x["status"] == y["status"]:
                agree_status += 1
    print(f"words compared: {total} | text agreement: "
          f"{agree_text}/{total} ({100*agree_text/max(total,1):.1f}%) | "
          f"status agreement: {agree_status}/{total}")
    print(f"disagreements: {len(diffs)}")
    for d in diffs:
        print(f"  - {d}")


if __name__ == "__main__":
    main()

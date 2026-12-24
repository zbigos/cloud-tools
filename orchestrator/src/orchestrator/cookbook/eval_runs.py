#!/usr/bin/env python3
"""Compare two transcriptions (toolkit/schema.json format) of the same page.

Usage: python -m orchestrator.cookbook.eval_runs A.json B.json [--show-agree]

Lines up the two word sequences with the fewest edits, so runs that split
lines or sections differently can still be compared. Reports text agreement
(case/diacritic-sensitive) and status changes, and lists every disagreement.
Intended for comparing runs of the same page; agreement is not accuracy.
``score`` measures one run against a known correct transcription instead.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

Doc = dict[str, Any]


@dataclass(frozen=True)
class Word:
    """One transcribed word and its place in the file."""

    where: str
    text: str
    status: str
    underlined: bool


Pair = tuple[Word | None, Word | None]


def words_of(data: Doc) -> list[Word]:
    """All words of a transcription in reading order."""
    return [Word(f"recipes[{ri}].{s['heading']}[{li}].{wi}", w["text"], w["status"],
                 bool(w.get("underlined")))
            for ri, r in enumerate(data["recipes"])
            for s in r["sections"]
            for li, line in enumerate(s["lines"])
            for wi, w in enumerate(line["words"])]


def align(a: list[Word], b: list[Word]) -> list[Pair]:
    """Pair up two word lists with the fewest substitutions, gaps and extras."""
    cost = [[i + j if not i or not j else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            cost[i][j] = min(cost[i - 1][j - 1] + (x.text != y.text),
                             cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    pairs: list[Pair] = []
    i, j = len(a), len(b)
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (a[i - 1].text != b[j - 1].text):
            i, j = i - 1, j - 1
            pairs.append((a[i], b[j]))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            pairs.append((a[i], None))
        else:
            j -= 1
            pairs.append((None, b[j]))
    return pairs[::-1]


@dataclass
class Comparison:
    """Two runs lined up. ``counts_a`` and ``counts_b`` are words by status."""

    total: int
    same_text: int
    same_status: int
    counts_a: Counter[str]
    counts_b: Counter[str]
    agreed: list[Pair] = field(default_factory=list)
    differing: list[Pair] = field(default_factory=list)


def compare(a: Doc, b: Doc) -> Comparison:
    """Line up two runs of the same page."""
    words_a, words_b = words_of(a), words_of(b)
    pairs = align(words_a, words_b)
    agreed = [(x, y) for x, y in pairs if x and y and x.text == y.text]
    return Comparison(
        total=len(pairs), same_text=len(agreed),
        same_status=sum(bool(x and y and x.status == y.status) for x, y in pairs),
        counts_a=Counter(w.status for w in words_a), counts_b=Counter(w.status for w in words_b),
        agreed=[*agreed], differing=[(x, y) for x, y in pairs if not (x and y and x.text == y.text)])


@dataclass
class Score:
    """One run measured against the correct text. ``certain_correct`` matters most:
    words marked certain are hardly checked again."""

    truth_words: int
    correct: int
    certain: int
    certain_correct: int
    underlines: int
    underlines_found: int
    wrong_certain: list[Pair] = field(default_factory=list)  # (truth, run)


def score(run: Doc, truth: Doc) -> Score:
    """Accuracy of ``run``. An invented word marked certain counts as wrong.

    A section heading that is printed on the page may be transcribed as a
    word or used as the heading only; neither is counted as a mistake.
    """
    headings = {s["heading"] for r in truth["recipes"] for s in r["sections"]}
    pairs = [(t, w) for t, w in align(words_of(truth), words_of(run))
             if t or (w and w.text not in headings)]
    certain = [(t, w) for t, w in pairs if w and w.status == "certain"]
    wrong: list[Pair] = [(t, w) for t, w in certain if not (t and w and t.text == w.text)]
    lined = [(t, w) for t, w in pairs if t and t.underlined]
    return Score(
        truth_words=sum(t is not None for t, _ in pairs),
        correct=sum(bool(t and w and t.text == w.text) for t, w in pairs),
        certain=len(certain), certain_correct=len(certain) - len(wrong),
        underlines=len(lined), underlines_found=sum(bool(w and w.underlined) for _, w in lined),
        wrong_certain=wrong)


def show(word: Word | None) -> str:
    """A word as the reports print it."""
    return f"{word.text!r} ({word.status})" if word else "(nothing)"


def place(pair: Pair) -> str:
    """Where a pair of words is, in run A if it has the word there."""
    word = pair[0] or pair[1]
    return word.where if word else "?"


def report(result: Comparison, *, show_agree: bool = False) -> list[str]:
    """The comparison as lines of text. ``show_agree`` lists the words that agree as well."""
    lines = [f"  agree {place(p)}: {show(p[0])} / {show(p[1])}" for p in result.agreed] \
        if show_agree else []
    percent = 100 * result.same_text / max(result.total, 1)
    lines.append(f"words compared: {result.total} | text agreement: "
                 f"{result.same_text}/{result.total} ({percent:.1f}%) | "
                 f"status agreement: {result.same_status}/{result.total}")
    lines.append(f"disagreements: {len(result.differing)}")
    lines += [f"  - {place(p)}: A={show(p[0])} vs B={show(p[1])}" for p in result.differing]
    return lines


def main() -> None:
    """Compare two files from the command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--show-agree", action="store_true")
    args = ap.parse_args()
    with open(args.a, encoding="utf-8") as f:
        a = json.load(f)
    with open(args.b, encoding="utf-8") as f:
        b = json.load(f)
    print(f"A: {args.a}\nB: {args.b}")
    print("\n".join(report(compare(a, b), show_agree=args.show_agree)))


if __name__ == "__main__":
    main()

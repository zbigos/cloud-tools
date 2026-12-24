"""Detect replies that go round in circles.

A model can get stuck and repeat a word, a sentence or a numbered line until it
runs out of tokens. Such a reply is discarded with a nudge, before it is run or
fed back as history that the model then imitates. Three in a row fail the job,
so a false alarm is expensive too: tables, matrices, JSON closers, SVG and CSV
all repeat themselves and are fine.

:func:`find_loop` in ``protocol.py`` decides which text is checked how.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import NotRequired, TypedDict

# A phrase or line this many times in a row is a loop in running text.
MIN_REPEATS = 4
# Summaries may list a few lines that differ only in their numbers.
MIN_FINAL_LINES = 12
# Inside the arguments of a tool call only a phrase that takes over a whole
# string counts: a file may hold four equal words in a row.
MIN_DEGENERATE_REPEATS = 20
MIN_DEGENERATE_SHARE = 0.5
MAX_UNIT_WORDS = 10


class Loop(TypedDict):
    """What repeats (``unit``), how many times in a row, and how many words it has."""

    unit: str
    count: int
    unit_words: int
    fuzzy: NotRequired[bool]  # the lines differ in counters, case or quotes


def _repeats(words: list[str], threshold: int) -> Iterator[Loop]:
    """Runs of the same n-gram, at least ``threshold`` times in a row."""
    for n in range(1, MAX_UNIT_WORDS + 1):
        i = 0
        while i + n <= len(words):
            unit = words[i:i + n]
            count, j = 1, i + n
            while words[j:j + n] == unit:
                count += 1
                j += n
            if count >= threshold:
                yield {"unit": " ".join(unit), "count": count, "unit_words": n}
                i = j
            else:
                i += 1


def _has_letters(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


def detect_loop(text: str, *, words_only: bool = False) -> Loop | None:
    """A phrase of 1 to 10 words that repeats at least 4 times in a row.

    ``words_only`` skips phrases without a letter: ``| --- | --- |``, closing
    brackets, rows of zeros.
    """
    for loop in _repeats(text.split(), MIN_REPEATS):
        if not words_only or _has_letters(loop["unit"]):
            return loop
    return None


def _normalize_line(line: str) -> str:
    """Drop what carries no content: digits, case, quotes, list markers.

    ``167. Line 167: "x"`` and ``168. Line 168: "x"`` become the same string.
    """
    line = re.sub(r"\d+", "", line.lower())
    line = re.sub(r"^\s*[-*•·.)\]]+\s*", "", line)
    return " ".join(line.replace('"', "").replace("'", "").split())


def detect_fuzzy_loop(text: str, *, min_lines: int = MIN_REPEATS,
                      words_only: bool = False) -> Loop | None:
    """Consecutive lines that are equal apart from their counters.

    :func:`detect_loop` only sees exact repeats, but a model can spiral by
    writing the same line with the next number (measured: 172 numbered
    "checks" of one ingredient).
    """
    pairs = [(raw, _normalize_line(raw)) for raw in text.splitlines() if raw.strip()]
    i = 0
    while i < len(pairs):
        line = pairs[i][1]
        j = i + 1
        while j < len(pairs) and pairs[j][1] == line:
            j += 1
        size = len(line.split())
        if size >= 2 and j - i >= min_lines and (not words_only or _has_letters(line)):
            return {"unit": pairs[i][0].strip()[:120], "count": j - i,
                    "unit_words": size, "fuzzy": True}
        i = j
    return None


def detect_degenerate(text: str) -> Loop | None:
    """A phrase with letters that repeats 20 times or more and is most of the text."""
    words = text.split()
    for loop in _repeats(words, MIN_DEGENERATE_REPEATS):
        if (_has_letters(loop["unit"])
                and loop["count"] * loop["unit_words"] >= MIN_DEGENERATE_SHARE * len(words)):
            return loop
    return None

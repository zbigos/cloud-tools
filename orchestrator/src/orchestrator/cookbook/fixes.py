"""The re-read stage: what it is asked to look at, and applying its answers."""

from __future__ import annotations

from typing import Any

from .config import GLYPH_ISSUE_KINDS

UNDERLINE_HINT = 'add "underlined": true or false to the entry of this word in "fixes"'


def reread_issues(issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The validator's issues that need another look at the scan."""
    return [{**issue, "how_to_fix": UNDERLINE_HINT} if issue["kind"] == "missing_underline" else issue
            for issue in issues if issue.get("kind") in GLYPH_ISSUE_KINDS]


def apply_reread_fixes(data: dict[str, Any], fixes: list[dict[str, Any]],
                       ) -> tuple[dict[str, Any], list[str]]:
    """Apply a re-read job's fixes to a transcription dict.

    A fix gives a word a new reading ("status" with "text" and "candidates"),
    an underline ("underlined": true or false), or both. Returns
    ``(data, errors)``; invalid fixes are reported, not applied.
    """
    errors: list[str] = []
    for fix in fixes:
        try:
            word = (data["recipes"][fix["recipe"]]["sections"][fix["section"]]
                    ["lines"][fix["line"]]["words"][fix["word_index"]])
        except (KeyError, IndexError, TypeError):
            errors.append(f"{fix}: bad index")
        else:
            if problem := _problem(fix):
                errors.append(f"{fix}: {problem}")
            else:
                _apply(fix, word)
    return data, errors


def _problem(fix: dict[str, Any]) -> str | None:
    if "underlined" in fix:
        if not isinstance(fix["underlined"], bool):
            return f"underlined must be true or false, got {fix['underlined']!r}"
        if "status" not in fix:
            return None  # the reading stays as it is
    status = fix.get("status")
    if status not in ("certain", "uncertain", "gave_up"):
        return f"bad status {status!r}"
    if status == "uncertain":
        candidates = fix.get("candidates") or []
        if len(candidates) != 3 or fix.get("text") != candidates[0]:
            return "uncertain needs 3 candidates with text == candidates[0]"
    if status == "certain" and not isinstance(fix.get("text"), str):
        return "certain needs a text"
    return None


def _apply(fix: dict[str, Any], word: dict[str, Any]) -> None:
    if "underlined" in fix:
        word["underlined"] = fix["underlined"]
    status = fix.get("status")
    if status is None:
        return
    word.update(text="?" if status == "gave_up" else fix["text"], status=status)
    if status == "uncertain":
        word["candidates"] = fix["candidates"]
    else:
        word.pop("candidates", None)

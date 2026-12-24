"""Applying the re-read stage's fixes, underlines included."""

from __future__ import annotations

from typing import Any

import pytest

from orchestrator.cookbook.fixes import apply_reread_fixes, reread_issues

AT = {"recipe": 0, "section": 0, "line": 0, "word_index": 0}


def apply(fix: dict[str, Any], word: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    page = {"recipes": [{"sections": [{"lines": [{"words": [dict(word)]}]}]}]}
    data, errors = apply_reread_fixes(page, [{**AT, **fix}])
    return data["recipes"][0]["sections"][0]["lines"][0]["words"][0], errors


WORD = {"text": "sól", "status": "uncertain", "candidates": ["sól", "sok", "sos"]}


@pytest.mark.parametrize("value", [True, False])
def test_an_underline_alone_keeps_the_reading(value: bool) -> None:
    assert apply({"underlined": value}, WORD) == ({**WORD, "underlined": value}, [])


def test_an_underline_can_come_with_a_reading() -> None:
    fix = {"text": "sok", "status": "certain", "underlined": True}
    assert apply(fix, WORD) == ({"text": "sok", "status": "certain", "underlined": True}, [])
    before = {**WORD, "underlined": True}  # a fix that says nothing about it leaves it
    assert apply({"text": "sok", "status": "certain"}, before)[0]["underlined"] is True


@pytest.mark.parametrize("fix", [
    {"underlined": "yes"}, {"underlined": None}, {"underlined": 1, "status": "gave_up"},
    {}, {"status": "certain"}, {"underlined": True, "status": "sure"}])
def test_invalid_fixes_change_nothing(fix: dict[str, Any]) -> None:
    word, errors = apply(fix, WORD)
    assert word == WORD and len(errors) == 1


def test_underline_issues_say_how_to_fix_them() -> None:
    kinds = ("missing_underline", "consistency", "ranking")
    underline, ranking = reread_issues([{"kind": kind} for kind in kinds])
    assert '"underlined"' in underline["how_to_fix"] and ranking == {"kind": "ranking"}


def test_apply_reread_fixes() -> None:
    data = {"recipes": [{"sections": [{"lines": [{"words": [
        {"text": "blada", "status": "certain"},
        {"text": "masła", "status": "uncertain",
         "candidates": ["masła", "mleka", "mąki"]},
        {"text": "?", "status": "gave_up"}]}]}]}]}
    fixed, errors = apply_reread_fixes(data, [
        {"recipe": 0, "section": 0, "line": 0, "word_index": 0,
         "text": "dużo", "status": "certain"},
        {"recipe": 0, "section": 0, "line": 0, "word_index": 1,
         "text": "mleka", "status": "uncertain",
         "candidates": ["mleka", "masła", "mąki"]},
        {"recipe": 0, "section": 0, "line": 0, "word_index": 2,
         "text": "x", "status": "bogus"},
        {"recipe": 9, "section": 0, "line": 0, "word_index": 0,
         "text": "y", "status": "certain"},
    ])
    assert errors and len(errors) == 2
    words = fixed["recipes"][0]["sections"][0]["lines"][0]["words"]
    assert words[0] == {"text": "dużo", "status": "certain"}
    assert words[1]["status"] == "uncertain" and words[1]["text"] == "mleka"
    assert "candidates" not in words[2] or words[2]["status"] == "gave_up"

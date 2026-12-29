"""Which action a reply means, and which replies are loops."""

from __future__ import annotations

import json
from typing import Any

import pytest

from orchestrator.agent.protocol import (AmbiguousReply, extract_json, find_loop,
                                         parse_error_hint)

READ = {"tool": "read_file", "args": {"path": "a"}}
EXEC = {"tool": "exec", "args": {"command": "rm -rf work"}}
R, X = json.dumps(READ), json.dumps(EXEC)


def write(content: str) -> dict[str, Any]:
    return {"tool": "write_file", "args": {"path": "f", "content": content}}


GAVE_UP = json.dumps({"words": [{"text": "?", "status": "gave_up"}] * 6})
SVG = "\n".join(f'<rect x="{x}" y="0" width="10" height="10" fill="#fff"/>' for x in range(30))
CSV = "name,value\n" + "\n".join(f"item {i}, {i * 2}" for i in range(40))
SPIRAL = "\n".join(f'{n}. Line {n}: "1 łyżeczka mąki" — yes.' for n in range(160, 175))

FINE = {
    "matrix": json.dumps(write("A = [0, 0, 0, 0, 0, 0]")),
    "file of zeros": json.dumps(write("0 " * 200)),
    "nested closers in a file": json.dumps(write("f = {\n a: {\n  b: {\n   c: {\n    d: {}\n } } } } }")),
    "pretty-printed action": json.dumps(
        {"tool": "spawn_ml_job", "args": {"a": {"b": {"c": {"d": {"e": {"f": 1}}}}}}}, indent=1),
    "table in a file": json.dumps(write("| a | b | c | d | e |\n| --- | --- | --- | --- | --- |")),
    "table in a summary": json.dumps({"final": "| a | b | c | d |\n| --- | --- | --- | --- |\n| 1 | 1 | 1 | 1 |"}),
    "table before the action": "| --- | --- | --- | --- |\n" + R,
    "six unreadable words": json.dumps(write(GAVE_UP)),
    "six unreadable words, pretty-printed": json.dumps(write(json.dumps(json.loads(GAVE_UP), indent=1))),
    "svg": json.dumps(write(SVG)),
    "csv": json.dumps(write(CSV)),
    "crop specs on their own lines": json.dumps(
        {"tool": "crop", "args": {"specs": [{"name": f"l{i}", "line": i} for i in range(9)]}}, indent=1),
    "short per-line summary": json.dumps({"final": "\n".join(f"line {i}: {i} words checked" for i in range(5))}),
    "thinking before the action": "The band shows masła masła, so I open it.\n" + R,
}
LOOPS = {
    "word, no action": "błyszczą " * 6,
    "phrase, no action": "is it masła or masło? " * 5,
    "numbered lines, no action": SPIRAL,
    "spiral cut off inside a write": '{"tool": "write_file", "args": {"path": "f", "content": "' + "masła " * 300,
    "spiral before an action": "is it masła or masło? " * 5 + R,
    "numbered lines before an action": SPIRAL + "\n" + R,
    "spiral after an action": R + " so I wait and see" * 5,
    "summary": json.dumps({"final": "done and checked " * 5}),
    "numbered lines in a summary": json.dumps({"final": SPIRAL}),
    "file that is nothing but a loop": json.dumps(write("mąki wrocławskiej " * 60)),
    "message that is nothing but a loop": json.dumps(
        {"tool": "report_status", "args": {"message": "reading " * 40}}),
}


@pytest.mark.parametrize("reply", FINE.values(), ids=FINE.keys())
def test_repetition_in_ordinary_content_is_no_loop(reply: str) -> None:
    assert find_loop(reply) is None


@pytest.mark.parametrize("reply", LOOPS.values(), ids=LOOPS.keys())
def test_spirals_are_caught(reply: str) -> None:
    assert find_loop(reply) is not None


QUOTED = write(f"First send {X} and then stop.")
BROKEN_QUOTE = '{"tool": "write_file", "args": {"path": "p", "content": "Send ' + X + ' now"}}'

CHOSEN = {
    "only one": (f"Let me look. {R}", READ),
    "the same twice": (f"I will send {R}\n{json.dumps(READ, indent=2)}", READ),
    "quoted in a string": (json.dumps(QUOTED), QUOTED),
    "after the reasoning": (f'to=self<|message|>I could run {X} but no.<|eom|><|start|>assistant '
                            f'to=read_file<|message|>{R}', READ),
    "bare arguments after the reasoning": (
        f'to=self<|message|>Maybe {X}<|eom|><|start|>assistant to=read_file<|message|>'
        '{"path": "a"}', READ),
    "no header after the reasoning": (f"to=self<|message|>Maybe {X}<|eom|>{R}", READ),
    "last of several messages": (f"to=commentary<|message|>{X}<|eom|>to=read_file<|message|>{R}", READ),
    "echo of the format": ('{"tool": "<name>", "args": {...}} ' + R, READ),
}


@pytest.mark.parametrize(("reply", "action"), CHOSEN.values(), ids=CHOSEN.keys())
def test_the_action_that_is_meant_is_chosen(reply: str, action: dict[str, Any]) -> None:
    assert extract_json(reply) == action


def test_different_actions_are_refused_with_a_hint() -> None:
    reply = f"I could run {X} but that would lose data. Better: {R}"
    with pytest.raises(AmbiguousReply):
        extract_json(reply)
    hint = parse_error_hint(reply)
    assert "2 different actions (exec, read_file)" in hint and "exactly one" in hint


def test_an_action_quoted_in_a_broken_one_is_not_run() -> None:
    """The quotes inside the content are not escaped, so the outer action does not parse."""
    with pytest.raises(ValueError):
        extract_json(BROKEN_QUOTE)


def test_extract_json_skips_prompt_echo_and_control_tokens() -> None:
    raw = (
        'to=self< |message|># task ... {"tool": "<name>", "args": {...}} '
        '... {"shape": "cpu3c-2"}\n'
        '< |start|>assistant to=exec< |message|>'
        '{"tool": "exec", "args": {"command": "ls -la"}}< |eot|>'
    )
    assert extract_json(raw) == {"tool": "exec", "args": {"command": "ls -la"}}
    assert extract_json('```json\n{"final": "done"}\n```') == {"final": "done"}


def test_extract_json_accepts_chat_template_tool_form() -> None:
    """The model sometimes answers in chat-template style: self/commentary
    turns, then `assistant to=<tool>` with bare JSON args. Take the LAST
    tool message and wrap it as an action."""
    raw = (
        ' to=self<|message|>Need read meta, vocabulary, schema, page.'
        '<|eom|><|start|>assistant to=commentary<|message|>'
        'Starting transcription — first reading the glossary.'
        '<|eom|><|start|>assistant to=read_file<|message|>{"path": "vocabulary.md"}'
    )
    assert extract_json(raw) == {"tool": "read_file",
                                  "args": {"path": "vocabulary.md"}}
    # Spaced marker variant also accepted.
    assert extract_json('< |start|>assistant to=read_file< |message|>{"path": "vocabulary.md"}') == {
        "tool": "read_file", "args": {"path": "vocabulary.md"}}
    # Wrapped form still wins over an earlier bare one.
    raw2 = ('<|start|>assistant to=read_file<|message|>{"path": "wrong.md"}\n'
            '{"tool": "crop", "args": {"band": 0}}')
    assert extract_json(raw2) == {"tool": "crop", "args": {"band": 0}}


def test_extract_json_tolerates_literal_newlines_in_strings() -> None:
    # Models write multi-line file contents with real line breaks in the
    # JSON string; strict parsing discarded the whole turn for that.
    action = extract_json('{"tool": "write_file", "args": {"path": "x.txt", '
                           '"content": "line one\nline two\n"}}')
    assert action["tool"] == "write_file"
    assert action["args"]["content"] == "line one\nline two\n"

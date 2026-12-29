"""What a model's reply means: the one action in it, or why there is none.

The reply is raw generated text (``reasoning_format: "none"``), so thoughts,
echoes of the prompt and chat-template markers surround the JSON action.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any, NamedTuple

from .loops import (MIN_FINAL_LINES, Loop, detect_degenerate, detect_fuzzy_loop,
                          detect_loop)

MAX_TOOL_OUTPUT_CHARS = 8000

# strict=False tolerates literal line breaks inside string values: models write
# multi-line file contents that way constantly, and discarding the whole turn
# for it taught them nothing.
_DECODER = json.JSONDecoder(strict=False)

# "<|start|>assistant to=exec<|message|>": the header of one message in the
# chat template. Models also write it with a space, as "< |message|>".
_HEADER_RE = re.compile(r"\bto=([A-Za-z_]\w*)\s*<\s*\|message\|>\s*")
_MESSAGE_END_RE = re.compile(r"<\s*\|(?:eom|eot|end)\|>")
_ACTION_START_RE = re.compile(r'\{\s*"(?:tool|final)"')
_REASONING = "self"
_NOT_TOOLS = {_REASONING, "commentary", "user", "system"}


class Found(NamedTuple):
    """An action and where it stands in the reply."""
    action: dict[str, Any]
    start: int
    end: int


class AmbiguousReply(ValueError):
    """The reply holds several different actions."""

    def __init__(self, found: list[Found]) -> None:
        self.found = found
        names = ", ".join(str(f.action.get("tool", "final")) for f in found[:6])
        super().__init__(
            f"your reply contained {len(found)} different actions ({names}), so none of them was "
            "run. Send exactly one JSON object. Take one step now and the next one after you have "
            "seen its result, and describe an action you decided against in words, not as JSON.")


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """The first ``limit`` characters, then a note saying how many more there were."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated, {len(text) - limit} more chars]"


def _actions(text: str) -> Iterator[Found]:
    """Every complete action in the reply, in order.

    Also accepts the chat-template form, a header that names the tool followed
    by its bare arguments. An action inside another one (quoted in the content
    of a file, say) is not reported.
    """
    named = {m.end(): m.group(1) for m in _HEADER_RE.finditer(text)
             if m.group(1) not in _NOT_TOOLS}
    start = text.find("{")
    while start >= 0:
        pos = start + 1
        try:
            obj, end = _DECODER.raw_decode(text, start)
        except json.JSONDecodeError as e:
            if _ACTION_START_RE.match(text, start):
                # A broken action: what it had already read is part of it.
                pos = max(pos, e.pos)
        except RecursionError:
            pass
        else:
            if "tool" in obj or "final" in obj:
                yield Found(obj, start, end)
                pos = end
            elif start in named:
                yield Found({"tool": named[start], "args": obj}, start, end)
                pos = end
        start = text.find("{", pos)


def _is_reasoning(text: str, position: int) -> bool:
    """Whether ``position`` is inside a message to ``self``."""
    header = None
    for header in _HEADER_RE.finditer(text, 0, position):
        pass  # keep the last one
    return (header is not None and header.group(1) == _REASONING
            and _MESSAGE_END_RE.search(text, header.end(), position) is None)


def find_action(text: str) -> Found:
    """The action to run.

    With chat-template headers it is the last action outside the reasoning.
    Without them nothing separates a plan from the decision, so different
    actions raise :class:`AmbiguousReply`; the same action twice is one.
    Raises ``ValueError`` if there is no action.
    """
    found = list(_actions(text))
    if _HEADER_RE.search(text):
        said = [f for f in found if not _is_reasoning(text, f.start)]
        if said:
            return said[-1]
    different = {json.dumps(f.action, sort_keys=True): f for f in found}
    if not different:
        raise ValueError("no JSON object in reply")
    if len(different) > 1:
        raise AmbiguousReply(list(different.values()))
    return found[-1]


def extract_json(text: str) -> dict[str, Any]:
    """The action to run, see :func:`find_action`."""
    return find_action(text).action


def parse_error_hint(reply: str) -> str:
    """Explain, as specifically as we can tell, why a reply had no action."""
    try:
        find_action(reply)
    except AmbiguousReply as e:
        return str(e)
    except ValueError:
        pass
    if "{" not in reply:
        return ("no JSON object found in your reply. Reply with exactly one "
                "JSON object and nothing else, e.g. "
                '{"tool": "report_status", "args": {"message": "..."}}.')
    if "|start|>" in reply or "assistant to=" in reply:
        return ("your reply used chat-template markers (to=self / "
                "to=commentary / <|start|> ...) and bare JSON arguments. "
                "Reply with exactly one object and no markers, e.g. "
                '{"tool": "read_file", "args": {"path": "vocabulary.md"}}.')
    return ("a JSON object was present but none parsed as an action "
            '{"tool": ...} / {"final": ...}. Common causes: literal line '
            "breaks inside string values (escape them as \\n), prose or "
            "other text around the JSON, or more than one message. Send "
            "exactly one JSON object, nothing before or after it.")


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def find_loop(reply: str) -> Loop | None:
    """The loop that makes a reply worthless, if there is one.

    A reply without an action is checked strictly. With one, the text around
    the action and a ``final`` summary are checked for repeated wording, and
    the arguments of a tool call only for a string that is nothing but a loop.
    """
    found = list(_actions(reply))
    if not found:
        return detect_loop(reply) or detect_fuzzy_loop(reply)
    around, pos = [], 0
    for f in found:
        around.append(reply[pos:f.start])
        pos = f.end
    for text in (*around, reply[pos:]):
        if loop := detect_loop(text, words_only=True) or detect_fuzzy_loop(text, words_only=True):
            return loop
    for f in found:
        if "final" in f.action:
            final = str(f.action["final"])
            loop = (detect_loop(final, words_only=True)
                    or detect_fuzzy_loop(final, min_lines=MIN_FINAL_LINES, words_only=True))
            if loop:
                return loop
        for text in _strings(f.action):
            if loop := detect_degenerate(text):
                return loop
    return None

"""Agents that are stuck: how much is tolerated, and what the agent is told meanwhile.

``loops.py`` and ``protocol.py`` find the bad replies; ``runtime.py`` counts them.
"""

from __future__ import annotations

import json
from typing import Any

from ..schema import Job
from ..store import JobStore
from .loops import Loop
from .tools.jobs import is_open_poll

# Consecutive unparseable replies before the run fails fast. A model
# echoing its prompt or emitting the wrong JSON shape does not recover
# by being told the same hint 24 times (measured on cookbook jobs).
MAX_CONSECUTIVE_PARSE_FAILURES = 3

# Consecutive looping replies (see loops.py) before the run fails
# fast. A rule in the prompt didn't stop them.
MAX_CONSECUTIVE_LOOPS = 3
# Same action (tool + args) dispatched this many times in a row is a
# loop too -- the tool result already told it the call failed/changed
# nothing. The third identical call is refused with a nudge.
MAX_IDENTICAL_CALL_STREAK = 3


def loop_feedback(loop: Loop) -> tuple[str, str]:
    """What the history shows in place of a looping reply, and the nudge that follows it."""
    if loop.get("fuzzy"):
        return (f"[reply discarded: near-duplicate lines -- "
                f"the same line repeated {loop['count']} times "
                f"(counters aside)]",
                f"loop: your last reply repeated the same line "
                f"{loop['count']} times in a row (only the "
                f"counter changed). Stop enumerating and take a "
                "different action now: change the tool, the "
                "arguments, or the approach -- or, if the work "
                "is genuinely stuck, use gave_up / a final "
                "summary instead of spinning. Do not re-send a "
                "reply that re-lists the same line.")
    return (f"[reply discarded: loop detected -- "
            f"{loop['unit']!r} repeated "
            f"{loop['count']} times]",
            f"loop: your last reply repeated {loop['unit']!r} "
            f"{loop['count']} times in a row. Stop repeating "
            "and take a different action now: change the "
            "tool, the arguments, or the approach -- or, if "
            "the work is genuinely stuck, use gave_up / a "
            "final summary instead of spinning. Do not "
            "re-send a reply that contains the repeated "
            "phrase.")


class RepeatGuard:
    """Spots an agent that sends the same call again and again without reading the result."""

    def __init__(self) -> None:
        self._last_key: str | None = None
        self._streak = 0

    def refusal(self, store: JobStore, job: Job, action: dict[str, Any]) -> dict[str, Any] | None:
        """The result to give instead of running ``action``, or None to run it. Ask once per call."""
        key = json.dumps(action, sort_keys=True, default=str)
        self._streak = self._streak + 1 if key == self._last_key else 1
        self._last_key = key
        if is_open_poll(store, job, action):
            self._streak = 0  # the answer can change: waiting is no loop
        if self._streak < MAX_IDENTICAL_CALL_STREAK:
            return None
        self._streak = 0
        return {"error": (
            f"you made this exact call {MAX_IDENTICAL_CALL_STREAK} "
            "times in a row. The result above already told you "
            "what happened -- change the tool, the arguments, "
            "or the approach, or finish. Do not re-send this "
            "call unchanged.")}

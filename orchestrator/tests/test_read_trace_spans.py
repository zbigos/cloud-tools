"""read_trace returns the span it was asked for."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_helpers import Agent, call


def spans(tmp_path: Path, fmt: str, *requests: dict[str, int], turns: int = 5) -> list[dict[str, Any]]:
    agent = Agent(tmp_path)
    target = agent.job()
    agent.run(target, *[call("report_status", message=f"step {i}") for i in range(1, turns + 1)])
    results, _ = agent.run(agent.job(), *[call("read_trace", job_id=target.id, format=fmt, **r)
                                          for r in requests])
    return results


@pytest.mark.parametrize("fmt", ["text", "json"])
def test_each_span_returns_only_its_part(tmp_path: Path, fmt: str) -> None:
    turns, messages, both, everything = spans(
        tmp_path, fmt, {"start_turn": 2, "end_turn": 3}, {"start_message": 2, "end_message": 2},
        {"start_turn": 1, "end_turn": 1, "start_message": 1, "end_message": 2}, {})
    assert (turns["messages"], turns["trace_entries"]) == (0, 2)
    assert (messages["messages"], messages["trace_entries"]) == (1, 0)
    assert (both["messages"], both["trace_entries"]) == (2, 1)
    assert everything["trace_entries"] == 6 and everything["messages"] > 6
    assert "step 2" in turns["trace"] and "step 4" not in turns["trace"]
    assert "autonomous agent" not in turns["trace"]  # the system prompt


def test_turns_go_by_the_numbers_in_the_overview(tmp_path: Path) -> None:
    """Only the last 50 turns are kept: here 12 to 61."""
    found, dropped = spans(tmp_path, "text", {"start_turn": 60, "end_turn": 60},
                           {"start_turn": 1, "end_turn": 4}, turns=60)
    assert found["trace_entries"] == 1 and "[turn 60]" in found["trace"]
    assert dropped["trace_entries"] == 0 and "turns 12 to 61" in dropped["note"]

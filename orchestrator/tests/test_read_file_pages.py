"""write_file, and paging through files with read_file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent_helpers import Agent, call, ml_job, scripted_runtime
from orchestrator.agent.protocol import MAX_TOOL_OUTPUT_CHARS
from orchestrator.schema import JobStatus


def read(tmp_path: Path, text: str, **args: Any) -> dict[str, Any]:
    agent = Agent(tmp_path)
    job = agent.job()
    (agent.workspace(job) / "f.txt").write_text(text, encoding="utf-8")
    [result], _ = agent.run(job, call("read_file", path="f.txt", **args))
    return result


def test_max_lines_is_honoured_and_lines_count_from_0(tmp_path: Path) -> None:
    text = "".join(f"line {i}\n" for i in range(100))
    result = read(tmp_path, text, start_line=1, max_lines=5)
    assert result["content"] == "".join(f"line {i}\n" for i in range(1, 6))
    assert (result["start_line"], result["returned_lines"], result["lines"]) == (1, 5, 100)
    assert result["next_start_line"] == 6 and "count from 0" in result["note"]


def test_the_last_page_says_there_is_no_more(tmp_path: Path) -> None:
    result = read(tmp_path, "a\nb\nc", start_line=1, max_lines=2)
    assert result["content"] == "b\nc" and result["returned_lines"] == 2
    assert "truncated" not in result and "next_start_line" not in result
    past = read(tmp_path / "past", "a\nb\nc", start_line=3)
    assert past["content"] == "" and "numbered 0 to 2" in past["note"]


@pytest.mark.parametrize("text", [
    "x" * 30000,                                            # one line
    '{"text": "żółć"}, ' * 2500 + "\nlast line\n",          # quotes double in JSON
    "".join(f"wiersz {i}\n" for i in range(5000)),
    "short\n" + "y" * 20000 + "\nshort\n",
], ids=["one line", "quotes", "many lines", "long line in the middle"])
def test_following_the_hints_reads_everything_once(tmp_path: Path, text: str) -> None:
    pages: list[str] = []
    args: dict[str, int] = {}
    for n in range(20):
        result = read(tmp_path / str(n), text, **args)
        assert len(json.dumps(result, ensure_ascii=False)) <= MAX_TOOL_OUTPUT_CHARS
        pages.append(result["content"])
        if "next_start_line" not in result:
            break
        args = {"start_line": result["next_start_line"], "start_char": result.get("next_start_char", 0)}
    assert "".join(pages) == text


def test_write_file_append_mode(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "big.py", "content": "line1\n"}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "big.py", "content": "line2\n", "append": True}}),
        json.dumps({"final": "built"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    assert (tmp_path / "agents" / job.id / "workspace" / "big.py").read_text() \
        == "line1\nline2\n"


def test_read_file_offset_alias_and_truncation_hint(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "write_file", "args": {
            "path": "big.txt", "content": "\n".join(f"line {i}" for i in range(2000))}}),
        json.dumps({"tool": "read_file", "args": {"path": "big.txt"}}),
        json.dumps({"tool": "read_file",
                    "args": {"path": "big.txt", "offset": 100}}),
        json.dumps({"final": "paged through it"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(job.id).messages
               if m.name == "read_file"]
    assert len(results) == 2
    first = json.loads(results[0].content)
    assert first["truncated"] is True and first["total_chars"] > 8000
    assert first["next_start_line"] > 0
    second = json.loads(results[1].content)
    assert second["start_line"] == 100 and "line 100" in second["content"]

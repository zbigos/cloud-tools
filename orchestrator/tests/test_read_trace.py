"""read_trace: overview, dump files and reading from the database."""

from __future__ import annotations

import json
from pathlib import Path

from agent_helpers import ml_job, scripted_runtime
from orchestrator.schema import JobStatus


def test_read_trace_overview_gives_counts_and_index(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "one", "progress_pct": 10}}),
        json.dumps({"final": "first done"}),
        json.dumps({"tool": "read_trace",
                    "args": {"job_id": "__TARGET__", "format": "text",
                             "overview": True}}),
        json.dumps({"final": "reviewed"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    first = ml_job(store)
    assert runtime.run(first.id).status is JobStatus.SUCCEEDED
    replies[2] = replies[2].replace("__TARGET__", first.id)
    second = ml_job(store)
    assert runtime.run(second.id).status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(second.id).messages
               if m.name == "read_trace"]
    assert results
    assert "turns=2" in results[0].content and "turn 1" in results[0].content
    assert "turn 2" in results[0].content
    # overview writes no dump file
    assert not list((tmp_path / "agents" / second.id / "workspace" / "traces").glob("*"))


def test_read_trace_dump_to_custom_path(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "one", "progress_pct": 10}}),
        json.dumps({"final": "first done"}),
        json.dumps({"tool": "read_trace",
                    "args": {"job_id": "__TARGET__", "format": "text",
                             "start_turn": 1, "end_turn": 1,
                             "dump_to": "deep-dive/turn1.txt"}}),
        json.dumps({"final": "reviewed"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    first = ml_job(store)
    assert runtime.run(first.id).status is JobStatus.SUCCEEDED
    replies[2] = replies[2].replace("__TARGET__", first.id)
    second = ml_job(store)
    assert runtime.run(second.id).status is JobStatus.SUCCEEDED
    dumped = tmp_path / "agents" / second.id / "workspace" / "deep-dive" / "turn1.txt"
    assert dumped.is_file() and "[turn 1]" in dumped.read_text()
    assert "[turn 2]" not in dumped.read_text()


def test_read_trace_reads_database_only(tmp_path: Path) -> None:
    # First job completes with a distinctive action; second reads its trace.
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "first job marker", "progress_pct": 50}}),
        json.dumps({"final": "first done"}),
        json.dumps({"tool": "read_trace",
                    "args": {"job_id": "__TARGET__", "format": "text"}}),
        json.dumps({"final": "reviewed"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    first = ml_job(store)
    assert runtime.run(first.id).status is JobStatus.SUCCEEDED
    replies[2] = replies[2].replace("__TARGET__", first.id)
    second = ml_job(store)
    done = runtime.run(second.id)
    assert done.status is JobStatus.SUCCEEDED
    trace_file = tmp_path / "agents" / second.id / "workspace" / "traces" / f"{first.id}.txt"
    assert trace_file.is_file()
    assert "first job marker" in trace_file.read_text()
    results = [m for m in store.get_ml_context(second.id).messages if m.name == "read_trace"]
    assert results and "first done" in results[0].content


def test_read_trace_span_returns_only_the_slice(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "one", "progress_pct": 10}}),
        json.dumps({"tool": "report_status",
                    "args": {"message": "two", "progress_pct": 50}}),
        json.dumps({"tool": "report_status",
                    "args": {"message": "three", "progress_pct": 90}}),
        json.dumps({"final": "first done"}),
        json.dumps({"tool": "read_trace",
                    "args": {"job_id": "__TARGET__", "format": "text",
                             "start_turn": 2, "end_turn": 3}}),
        json.dumps({"final": "reviewed"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    first = ml_job(store)
    assert runtime.run(first.id).status is JobStatus.SUCCEEDED
    replies[4] = replies[4].replace("__TARGET__", first.id)
    second = ml_job(store)
    assert runtime.run(second.id).status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(second.id).messages
               if m.name == "read_trace"]
    assert results
    assert "[turn 2]" in results[0].content and "[turn 3]" in results[0].content
    assert "[turn 1]" not in results[0].content and "[turn 4]" not in results[0].content

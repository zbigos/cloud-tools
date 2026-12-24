"""Agents that go round in circles or never send a usable reply."""

from __future__ import annotations

import json
from pathlib import Path

from agent_helpers import ml_job, scripted_runtime
from orchestrator.agent.loops import detect_fuzzy_loop, detect_loop
from orchestrator.agent.stuck import MAX_CONSECUTIVE_LOOPS, MAX_CONSECUTIVE_PARSE_FAILURES
from orchestrator.schema import JobStatus


def test_detect_loop_flags_repeated_phrase() -> None:
    assert detect_loop('{"tool": "report_status", "args": {"message": "ok"}}') is None
    loop = detect_loop("the word błyszczą błyszczą błyszczą błyszczą błyszczą")
    assert loop and loop["unit"] == "błyszczą" and loop["count"] >= 4
    loop = detect_loop("I cannot tell whether it is masła masła masła masła")
    assert loop and loop["count"] == 4
    # Two repeats are not a loop.
    assert detect_loop("masła masła is fine here") is None


def test_detect_fuzzy_loop_flags_numbered_enumeration_spiral() -> None:
    spiral = "\n".join(
        f'{n}. Line {n}: "1 łyżeczka mąki wrocławskej" — s21: '
        f'"1 łyżeczka mąki wrocławskej" — yes.' for n in range(167, 173))
    loop = detect_fuzzy_loop(spiral)
    assert loop and loop["fuzzy"] is True and loop["count"] == 6
    # Three near-duplicates are below threshold.
    assert detect_fuzzy_loop("\n".join(spiral.splitlines()[:3])) is None
    # A genuine numbered list differs in content, not just counters.
    assert detect_fuzzy_loop(
        "1. mąki\n2. cukru\n3. jajka\n4. mleka") is None
    # Single-line prose is the verbatim detector's job, not fuzzy's.
    assert detect_fuzzy_loop("one long line with no breaks") is None
    # Case / quote differences alone still normalize away.
    assert detect_fuzzy_loop(
        '1. "MĄKI" wrocławska\n2. mąki wrocławska\n3. Mąki wrocławska\n'
        '4. mąki wrocławska') is not None


def test_runtime_intervenes_on_looping_reply(tmp_path: Path) -> None:
    replies = [
        "błyszczą błyszczą błyszczą błyszczą błyszczą błyszczą",
        json.dumps({"tool": "report_status", "args": {"message": "recovered"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    ctx = store.get_ml_context(done.id)
    assert any("loop detected" in m.content for m in ctx.messages)
    assert any(m.name == "loop" for m in ctx.messages)
    # The raw looping reply is in the trace, not in history.
    assert "błyszczą" in ctx.state["trace"][0]["reply"]


def test_runtime_intervenes_on_fuzzy_enumeration_loop(tmp_path: Path) -> None:
    spiral = "\n".join(
        f'{n}. Line {n}: "1 łyżeczka mąki wrocławskej" — s21: '
        f'"1 łyżeczka mąki wrocławskej" — yes.' for n in range(160, 168))
    replies = [
        spiral,
        json.dumps({"tool": "report_status", "args": {"message": "recovered"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    ctx = store.get_ml_context(done.id)
    assert any("near-duplicate lines" in m.content for m in ctx.messages)
    assert any(m.name == "loop" for m in ctx.messages)
    # The spiralling reply is in the trace only, never executed.
    assert "160. Line 160" in ctx.state["trace"][0]["reply"]


def test_runtime_fails_after_repeated_loops(tmp_path: Path) -> None:
    replies = ["word word word word word"] * MAX_CONSECUTIVE_LOOPS
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.FAILED
    assert "looping replies" in (done.error or "")


def test_runtime_fails_fast_on_repeated_unparseable_replies(tmp_path: Path) -> None:
    replies = ['prose, not JSON'] * (MAX_CONSECUTIVE_PARSE_FAILURES + 2)
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store)
    done = runtime.run(job.id)
    assert done.status is JobStatus.FAILED
    assert "unparseable" in (done.error or "")
    # Only the circuit-breaker count of turns ran, not all canned replies.
    assert len(backend.calls) == MAX_CONSECUTIVE_PARSE_FAILURES
    assert store.get_ml_context(job.id).state["trace"]


def test_runtime_refuses_identical_call_streak(tmp_path: Path) -> None:
    call = json.dumps({"tool": "report_status",
                       "args": {"message": "same", "progress_pct": 10}})
    replies = [call, call, call,
               json.dumps({"tool": "report_status",
                           "args": {"message": "different"}}),
               json.dumps({"final": "done"})]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "report_status"]
    assert len(results) == 4  # third identical call refused, not executed
    assert "exact call 3 times" in results[2].content

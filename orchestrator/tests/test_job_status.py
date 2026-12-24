"""Waiting for a child with job_status."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from agent_helpers import Agent, call, make_runtime, ml_job, scripted_runtime
from orchestrator import Job, JobStatus, MLContext, ScriptedBackend


@pytest.fixture
def family(tmp_path: Path) -> tuple[Agent, Job, Job]:
    agent = Agent(tmp_path)
    parent = agent.job()
    return agent, parent, agent.job(parent)


def finish(agent: Agent, job: Job, summary: str) -> None:
    agent.store.set_ml_context(job.id, MLContext(job_id=job.id, summary=summary))
    for status in (JobStatus.PROVISIONING, JobStatus.RUNNING, JobStatus.SUCCEEDED):
        agent.store.update_status(job.id, status)


def test_polling_a_running_child_is_never_refused(family: tuple[Agent, Job, Job]) -> None:
    agent, parent, child = family
    results, _ = agent.run(parent, *[call("job_status", job_id=child.id)] * 7)
    assert [r.get("status") for r in results] == ["queued"] * 7


def test_a_finished_child_reports_its_summary(family: tuple[Agent, Job, Job]) -> None:
    agent, parent, child = family
    finish(agent, child, "a boy in Wadowice, sunny")
    results, _ = agent.run(parent, *[call("job_status", job_id=child.id, wait_s=60)] * 3)
    assert results[0]["summary"] == "a boy in Wadowice, sunny"
    assert results[0]["waited_s"] == 0  # nothing left to wait for
    assert "times in a row" in results[2]["error"]  # its state cannot change any more


def test_the_answer_after_many_polls_is_given(family: tuple[Agent, Job, Job],
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    agent, parent, child = family
    naps: list[float] = []

    def nap(seconds: float) -> None:
        naps.append(seconds)
        if len(naps) == 4:
            finish(agent, child, "drawn")

    monkeypatch.setattr("orchestrator.agent.tools.jobs.time.sleep", nap)
    results, _ = agent.run(parent, *[call("job_status", job_id=child.id, wait_s=45)] * 5)
    assert [r["status"] for r in results] == ["queued"] * 3 + ["succeeded"] * 2
    assert results[3]["summary"] == "drawn"


def test_other_calls_are_still_refused_the_third_time(family: tuple[Agent, Job, Job]) -> None:
    agent, parent, _ = family
    results, _ = agent.run(parent, *[call("report_status", message="same")] * 3)
    assert "times in a row" in results[2]["error"]


def test_job_status_wait_s_blocks_and_reports(tmp_path: Path) -> None:
    store, backend, runtime = scripted_runtime(tmp_path, [
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"prompt": "child", "model": "glimmer-1.5"}}}),
        json.dumps({"final": "ok"}),
    ])
    job = ml_job(store)
    runtime.run(job.id)
    child = store.children(job.id)[0]

    # A second runtime against the same store waits on the child.
    runtime2 = make_runtime(store, ScriptedBackend([
        json.dumps({"tool": "job_status",
                    "args": {"job_id": child.id, "wait_s": 0.2}}),
        json.dumps({"final": "checked"}),
    ]), tmp_path)
    started = time.monotonic()
    runtime2.run(store.reopen(job.id).id)
    assert time.monotonic() - started >= 0.2
    tool_msgs = [m.content for m in store.get_ml_context(job.id).messages
                 if m.role == "tool" and m.name == "job_status"]
    assert json.loads(tool_msgs[-1])["waited_s"] == 0.2

"""Waiting for a child with job_status."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_helpers import Agent, call
from orchestrator import Job, JobStatus, MLContext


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

    monkeypatch.setattr("orchestrator.agent_spawn.time.sleep", nap)
    results, _ = agent.run(parent, *[call("job_status", job_id=child.id, wait_s=45)] * 5)
    assert [r["status"] for r in results] == ["queued"] * 3 + ["succeeded"] * 2
    assert results[3]["summary"] == "drawn"


def test_other_calls_are_still_refused_the_third_time(family: tuple[Agent, Job, Job]) -> None:
    agent, parent, _ = family
    results, _ = agent.run(parent, *[call("report_status", message="same")] * 3)
    assert "times in a row" in results[2]["error"]

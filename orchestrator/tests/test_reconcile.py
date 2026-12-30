"""A new scheduler on the runs an earlier one left, one case at a time, in one process."""

import os
import signal
import subprocess
from pathlib import Path
from typing import Any

import pytest
from agent_helpers import Agent, call
from cpu_app import CpuApp

from orchestrator import JobStatus
from orchestrator.cpu_jobs.run_dir import RunDir


@pytest.fixture
def c(tmp_path: Path) -> CpuApp:
    return CpuApp(tmp_path)


def _podctl_pid(c: CpuApp, job_id: str) -> int:
    pid = RunDir(c.store.path.parent / "runs", job_id).progress(1).pid
    assert pid
    return pid


def test_a_run_that_finished_meanwhile_is_settled(c: CpuApp) -> None:
    job = c.job()
    c.app.tick()
    directory = RunDir(c.store.path.parent / "runs", job.id)
    while directory.is_running():
        pass
    c.restart()
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.SUCCEEDED and c.podctl.destroyed == ["pod0"]


def test_a_running_one_is_followed_again_and_can_be_cancelled(c: CpuApp) -> None:
    job = c.job()
    c.podctl.hold("running")
    c.tick_to(job, JobStatus.RUNNING)
    c.restart()
    assert c.app.running_cpu_jobs() == 1
    c.app.tick()
    assert c.status(job) is JobStatus.RUNNING
    c.app.cancel_job(job.id)
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.CANCELLED and c.podctl.destroyed == ["pod0"]
    assert c.podctl.calls("destroy") == []  # podctl did it, on our signal


@pytest.mark.parametrize("ls_fails", [0, 3])
def test_a_pod_whose_podctl_died_is_destroyed(c: CpuApp, ls_fails: int) -> None:
    job = c.job()
    c.podctl.hold("running")
    c.tick_to(job, JobStatus.RUNNING)
    os.kill(_podctl_pid(c, job.id), signal.SIGKILL)
    c.podctl.behave(ls_fails=ls_fails)
    c.restart()
    for _ in range(ls_fails):
        c.app.tick()
        assert c.status(job) is JobStatus.RUNNING  # we can't tell what is left: change nothing
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.FAILED and "podctl died" in c.error(job)
    assert c.podctl.destroyed == ["pod0"] and len(c.podctl.created) == 1


def test_a_pod_whose_id_was_never_reported_is_found_by_name(c: CpuApp) -> None:
    job = c.job()
    c.podctl.hold("created")
    c.app.tick()
    directory = RunDir(c.store.path.parent / "runs", job.id)
    while not c.podctl.created or "created" not in directory.progress(1).phases:
        pass
    os.kill(_podctl_pid(c, job.id), signal.SIGKILL)
    events = directory.path / "events.jsonl"
    events.write_text("".join(events.read_text().splitlines(keepends=True)[:2]))  # started, creating
    c.restart()
    c.tick_until(lambda: c.podctl.destroyed == ["pod0"])
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.FAILED and c.podctl.pods() == {}


def test_a_launch_that_never_happened_is_repeated_once(c: CpuApp, monkeypatch: pytest.MonkeyPatch) -> None:
    popen = subprocess.Popen

    def die(argv: list[str], **options: Any) -> Any:
        if "run" in argv:
            raise KeyboardInterrupt  # not an Exception, so nothing cleans up, as if killed
        return popen(argv, **options)

    job = c.job()
    with monkeypatch.context() as patch:
        patch.setattr("orchestrator.cpu_jobs.run_dir.subprocess.Popen", die)
        with pytest.raises(KeyboardInterrupt):
            c.app.tick()
    assert c.status(job) is JobStatus.ALLOCATING
    c.restart()
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.SUCCEEDED
    assert c.podctl.created == [f"orch-{job.id[:12]}-2"] and len(c.podctl.calls("run")) == 1


def test_a_job_from_before_the_ledger_fails_and_its_pod_is_destroyed(c: CpuApp) -> None:
    c.podctl.hold("running")
    lost, untouched = c.job(), c.job()
    c.podctl.path.with_name("pods.json").write_text('{"old1": {"id": "old1", "name": "x", "status": "running"}}')
    for status in (JobStatus.ALLOCATING, JobStatus.PROVISIONING, JobStatus.RUNNING):
        c.store.update_status(lost.id, status)
    c.store.attach_instance(lost.id, "old1", provider="runpod")
    c.restart()
    assert c.status(lost) is JobStatus.FAILED and "left no record" in c.error(lost)
    assert c.status(untouched) is JobStatus.QUEUED
    c.podctl.release("running")
    c.tick_until(c.settled)
    assert "old1" in c.podctl.destroyed


def test_files_of_an_agents_job_go_only_when_podctl_is_done(tmp_path: Path) -> None:
    agent = Agent(tmp_path)
    job = agent.job()
    agent.run(job, call("exec", command="echo v1 > a"),
              call("spawn_cpu_job", spec={"shape": "cpu3c-2", "image": "i", "command": "c", "upload": "."}))
    [child] = agent.store.children(job.id)
    staged = agent.root / job.id / "outgoing" / child.id
    c = CpuApp(tmp_path)
    c.podctl.hold("running")
    c.podctl.hold("destroying")
    c.tick_to(child, JobStatus.RUNNING)
    c.app.cancel_job(child.id)
    c.restart()
    c.app.tick()
    assert staged.exists() and c.status(child) is JobStatus.CANCELLED
    c.podctl.release("destroying")
    c.tick_until(c.settled)
    assert not staged.exists() and c.podctl.pods() == {}

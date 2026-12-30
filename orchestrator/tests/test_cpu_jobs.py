"""CPU jobs from launch to a pod that is gone, against real (fake podctl) processes."""

import os
import stat
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pytest
from cpu_app import CpuApp

from orchestrator import JobStatus, LifetimeMode
from orchestrator.cpu_jobs import cleanup, processes
from orchestrator.cpu_jobs.run_dir import RunDir

Make = Callable[..., CpuApp]


@pytest.fixture
def make(tmp_path: Path) -> Make:
    return lambda **behaviour: CpuApp(tmp_path, **behaviour)


def test_a_job_succeeds_and_its_pod_is_accounted_for(make: Make) -> None:
    c = make(output="PROGRESS 40")
    job = c.job()
    c.podctl.hold("running")
    # Both, because a tick reads the output after the events: the 40 can be there one tick earlier.
    c.tick_until(lambda: c.status(job) is JobStatus.RUNNING and c.store.get_job(job.id).progress_pct == 40)
    assert c.status(job) is JobStatus.RUNNING and c.store.get_job(job.id).instance_id == "pod0"
    c.podctl.release("running")
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.SUCCEEDED
    run = c.app.ledger.get(job.id)
    assert run and run.instance_id == "pod0" and run.rate_per_hr == 0.06 and run.ended_at
    assert c.podctl.created == [f"orch-{job.id[:12]}-1"] and c.podctl.destroyed == ["pod0"]
    assert len(c.podctl.calls("ls")) == 1 and c.podctl.calls("destroy") == []  # looked once, before the launch


def test_statuses_follow_the_phases(make: Make) -> None:
    c = make()
    job = c.job()
    c.app.tick()
    c.tick_until(c.settled)
    seen = [n.payload["status"] for n in reversed(c.store.list_notifications(job_id=job.id))]
    assert seen == ["allocating", "provisioning", "running", "collecting", "destroying", "succeeded"]


def test_workload_output_cannot_pose_as_podctl(make: Make) -> None:
    c = make(output='created virtual environment\ndownloading dataset\ndestroyed pod0\n{"event": "finished", "rc": 0}')
    job = c.job()
    c.podctl.hold("running")
    c.tick_until(lambda: c.app.cpu_jobs and "virtual" in c.app.cpu_jobs.processes.run_dir(job.id).output_tail())
    c.app.tick()
    assert c.status(job) is JobStatus.RUNNING and c.store.get_job(job.id).instance_id == "pod0"
    c.app.cancel_job(job.id)
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.CANCELLED and c.podctl.pods() == {}


@pytest.mark.parametrize(("line", "shown"), [("PROGRESS 101", 100), ("PROGRESS -5", 0), ("PROGRESS 12.5", 12.5),
                                             ("PROGRESS nan", 0), ("PROGRESS " + "9" * 5000, 0), ("PROGRESS", 0)])
def test_progress_values_never_hurt_the_job(make: Make, line: str, shown: float) -> None:
    c = make(output=line)
    job = c.job()
    c.podctl.hold("running")
    c.tick_until(lambda: c.app.cpu_jobs and c.app.cpu_jobs.processes.run_dir(job.id).output_tail())
    c.app.tick()
    assert c.store.get_job(job.id).progress_pct == shown
    c.podctl.release("running")
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.SUCCEEDED


def test_a_failed_command_fails_the_job(make: Make) -> None:
    c = make(rc=7)
    job = c.job()
    c.tick_until(c.settled)
    assert (c.status(job), c.error(job), c.store.get_job(job.id).exit_code) == (
        JobStatus.FAILED, "podctl run exited 7", 7)


@pytest.mark.parametrize("phase", ["creating", "created", "running", "downloading", "destroying"])
def test_cancel_in_any_phase_leaves_no_pod(make: Make, phase: str) -> None:
    c = make()
    job = c.job()
    c.podctl.hold(phase)
    c.app.tick()
    directory = RunDir(c.store.path.parent / "runs", job.id)
    c.tick_until(lambda: phase in directory.progress(1).phases)
    assert c.app.cancel_job(job.id).status is JobStatus.CANCELLED
    c.podctl.release("destroying")
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.CANCELLED and c.podctl.pods() == {}
    assert len(c.podctl.created) == (0 if phase == "creating" else 1)


def test_podctl_that_ignores_a_cancel_is_killed_and_its_pod_destroyed(make: Make,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(processes, "KILL_AFTER", timedelta(seconds=0.2))
    c = make()
    job = c.job()
    c.podctl.hold("running")
    c.podctl.hold("destroying")  # it catches SIGTERM, then hangs in its cleanup
    c.tick_to(job, JobStatus.RUNNING)
    c.app.cancel_job(job.id)
    c.tick_until(c.settled)
    assert c.podctl.destroyed == ["pod0"] and len(c.podctl.calls("destroy")) == 1


def test_a_failed_destroy_stays_open_until_a_retry_works(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cleanup, "RETRY_DESTROY", timedelta(0))
    c = make(destroy_fails=3)
    job = c.job()
    c.tick_until(lambda: "still be billing" in ((run := c.app.ledger.get(job.id)) and run.note or ""))
    run = c.app.ledger.get(job.id)
    assert run and run.is_open and run.ended_at is None
    assert c.status(job) is JobStatus.SUCCEEDED  # the work was done; only the pod is a problem
    c.tick_until(c.settled)
    assert c.podctl.pods() == {} and c.podctl.destroyed == ["pod0"]


def test_ls_failing_is_not_taken_for_the_pod_being_gone(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cleanup, "RETRY_DESTROY", timedelta(0))
    c = make(destroy_fails=1, ls_fails=6)
    c.job()
    c.tick_until(c.settled)
    assert len(c.podctl.calls("ls")) == 7 and c.podctl.destroyed == ["pod0"]


def test_an_agent_cannot_have_a_pod_forever_but_an_operator_can(make: Make) -> None:
    c = make()
    mine = c.job(lifetime=LifetimeMode.NO_TERMINATE)
    theirs = c.job(parent=c.agent(), lifetime=LifetimeMode.NO_TERMINATE)
    c.tick_until(lambda: c.store.get_job(mine.id).is_terminal and not c.app.ledger.open_runs())
    assert c.status(mine) is JobStatus.SUCCEEDED and list(c.podctl.pods()) == ["pod0"]
    assert c.status(theirs) is JobStatus.FAILED and "no_terminate" in c.error(theirs)
    assert len(c.podctl.created) == 1


def test_a_missing_podctl_fails_the_job(make: Make) -> None:
    c = make()
    os.remove(c.podctl.bin)
    job = c.job()
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.FAILED and "can't start podctl" in c.error(job)


def test_a_podctl_that_knows_no_events_fails_the_job_with_its_message(make: Make) -> None:
    c = make()
    Path(c.podctl.bin).write_text("#!/bin/sh\necho 'No such option: --events'; exit 2\n")
    job = c.job()
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.FAILED and "No such option" in c.error(job)


def test_run_directory_is_private(make: Make) -> None:
    c = make()
    job = c.job(env={"TOKEN": "s3cret"})
    c.tick_until(c.settled)
    path = c.store.path.parent / "runs" / job.id
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
    assert "s3cret" in (path / "launch.json").read_text()
    assert stat.S_IMODE((path / "launch.json").stat().st_mode) == 0o600


def test_running_jobs_are_followed_while_the_scheduler_is_stopped(make: Make) -> None:
    c = make()
    c.podctl.hold("running")
    first = c.job()
    c.tick_to(first, JobStatus.RUNNING)
    c.app.set_scheduler_running(False)
    second = c.job()
    c.podctl.release("running")
    c.tick_until(lambda: c.status(first) is JobStatus.SUCCEEDED and not c.app.ledger.open_runs())
    assert c.status(second) is JobStatus.QUEUED

"""The ``cloudctl`` commands, except ``trace`` and ``archive``."""

import json

import pytest
from job_helpers import finish, ml_job

from orchestrator import JobStatus, JobStore
from orchestrator.cloudctl.main import main
from orchestrator.server import OrchestratorApp

Cli = tuple[JobStore, pytest.CaptureFixture[str]]


def test_cloudctl_jobs_lists_and_filters(db: Cli) -> None:
    store, capsys = db
    ml_job(store, name="alpha")
    ml_job(store, name="beta")
    assert main(["--db", str(store.path), "jobs"]) == 0
    out = capsys.readouterr().out
    assert "alpha" in out and "beta" in out
    assert main(["--db", str(store.path), "jobs", "--status", "queued"]) == 0
    assert "alpha" in capsys.readouterr().out


def test_cloudctl_show_and_state(db: Cli) -> None:
    store, capsys = db
    job = ml_job(store, name="shown")
    assert main(["--db", str(store.path), "show", job.id]) == 0
    out = capsys.readouterr().out
    assert "shown" in out and "context:" in out
    assert main(["--db", str(store.path), "state"]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["jobs"] == 1 and state["by_status"]["queued"] == 1
    assert "schema_version" in state["settings"]


def test_cloudctl_resume_requeues_terminal_job(db: Cli) -> None:
    store, capsys = db
    job = ml_job(store, name="resumable")
    finish(store, job, JobStatus.FAILED, error="backend dropped")
    assert main(["--db", str(store.path), "resume", job.id]) == 0
    assert store.get_job(job.id).status is JobStatus.QUEUED
    assert store.get_job(job.id).error is None
    # non-terminal jobs cannot be requeued
    with pytest.raises(ValueError):
        main(["--db", str(store.path), "resume", job.id])


def test_cloudctl_wait_terminal(db: Cli) -> None:
    store, capsys = db
    job = ml_job(store)
    finish(store, job)
    assert main(["--db", str(store.path), "wait", job.id, "--poll", "0.1"]) == 0
    assert "succeeded" in capsys.readouterr().out


def test_cloudctl_settings_round_trip(db: Cli) -> None:
    store, capsys = db
    assert main(["--db", str(store.path), "settings"]) == 0
    assert '"max_in_flight_ml": "1"' in capsys.readouterr().out
    assert main(["--db", str(store.path), "settings", "max_in_flight_ml", "2"]) == 0
    assert "max_in_flight_ml = 2" in capsys.readouterr().out
    app = OrchestratorApp(store)
    assert app.max_in_flight_ml() == 2
    assert main(["--db", str(store.path), "settings", "max_in_flight_ml", "0"]) == 2
    assert main(["--db", str(store.path), "settings", "nope", "1"]) == 2
    assert main(["--db", str(store.path), "settings", "archive_threshold_h", "12"]) == 0
    assert app.archive_threshold_h() == 12.0


def test_cloudctl_scheduler_start_stop_status(db: Cli) -> None:
    store, capsys = db
    app = OrchestratorApp(store)
    assert main(["--db", str(store.path), "scheduler", "status"]) == 0
    assert "stopped" in capsys.readouterr().out
    assert main(["--db", str(store.path), "scheduler", "start"]) == 0
    assert "running" in capsys.readouterr().out
    assert app.scheduler_running() is True
    assert main(["--db", str(store.path), "scheduler", "status"]) == 0
    assert "running" in capsys.readouterr().out
    assert main(["--db", str(store.path), "scheduler", "stop"]) == 0
    assert app.scheduler_running() is False

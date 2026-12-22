import json

import pytest

from orchestrator import JobStore
from orchestrator.agent import BackendReply
from orchestrator.cloudctl import main
from orchestrator.ml import MLContext, MLJobSpec
from orchestrator.schema import JobStatus
from orchestrator.server import OrchestratorApp
from orchestrator.agent import AgentRuntime
from orchestrator.notifications import Router
from test_agent import FakeSandbox


@pytest.fixture
def db(tmp_path, monkeypatch, capsys):
    store = JobStore(tmp_path / "jobs.db")
    monkeypatch.setattr("sys.argv", ["cloudctl"])
    return store, capsys


def _ml_job(store, prompt="go", name=None):
    job = store.create_job(MLJobSpec(prompt=prompt, model="glimmer-1.5"),
                           owner_id="operator", name=name)
    return job


def test_cloudctl_jobs_lists_and_filters(db):
    store, capsys = db
    _ml_job(store, name="alpha")
    _ml_job(store, name="beta")
    assert main(["--db", str(store.path), "jobs"]) == 0
    out = capsys.readouterr().out
    assert "alpha" in out and "beta" in out
    assert main(["--db", str(store.path), "jobs", "--status", "queued"]) == 0
    assert "alpha" in capsys.readouterr().out


def test_cloudctl_show_and_state(db):
    store, capsys = db
    job = _ml_job(store, name="shown")
    assert main(["--db", str(store.path), "show", job.id]) == 0
    out = capsys.readouterr().out
    assert "shown" in out and "context:" in out
    assert main(["--db", str(store.path), "state"]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["jobs"] == 1 and state["by_status"]["queued"] == 1
    assert "schema_version" in state["settings"]


class _ReasoningBackend:
    def complete(self, messages, *, model=None, job_id=None):
        return BackendReply(content='{"final": "done"}',
                            reasoning="first I check the layout")


def test_cloudctl_trace_text_and_json(db, tmp_path):
    store, capsys = db
    runtime = AgentRuntime(
        store, Router(store), backend=_ReasoningBackend(),
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    job = _ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED

    assert main(["--db", str(store.path), "trace", job.id]) == 0
    out = capsys.readouterr().out
    assert "first I check the layout" in out
    assert '{"final": "done"}' in out

    assert main(["--db", str(store.path), "trace", job.id, "--format", "json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["trace"][0]["reasoning"] == "first I check the layout"
    assert record["trace"][0]["action"] == {"final": "done"}

    assert main(["--db", str(store.path), "trace", job.id, "--turn", "99"]) == 0
    assert "turn 1" not in capsys.readouterr().out


def test_cloudctl_archive_by_name_dry_run_then_yes(db):
    store, capsys = db
    keep = _ml_job(store, name="synth-transcribe")
    drop = _ml_job(store, name="synth-transcribe-trace-review")
    for j in (keep, drop):
        store.update_status(j.id, JobStatus.PROVISIONING)
        store.update_status(j.id, JobStatus.RUNNING)
        store.update_status(j.id, JobStatus.SUCCEEDED)
    # dry run: lists but changes nothing
    assert main(["--db", str(store.path), "archive", "--name", "*trace-review*"]) == 0
    assert drop.id[:8] in capsys.readouterr().out
    assert store.get_job(drop.id).archived is False
    # --yes archives (nothing is deleted), the parent survives unarchived
    assert main(["--db", str(store.path), "archive", "--name", "*trace-review*",
                 "--yes"]) == 0
    assert "archived 1 job(s)" in capsys.readouterr().out
    assert store.get_job(drop.id).archived is True
    assert store.get_job(keep.id).archived is False
    # unarchive brings it back
    assert main(["--db", str(store.path), "unarchive", "--name", "*trace-review*",
                 "--yes"]) == 0
    assert store.get_job(drop.id).archived is False


def test_cloudctl_archive_older_than_and_nonterminal_guard(db):
    store, capsys = db
    old = _ml_job(store, name="ancient")
    store.update_status(old.id, JobStatus.PROVISIONING)
    store.update_status(old.id, JobStatus.RUNNING)
    store.update_status(old.id, JobStatus.SUCCEEDED)
    import sqlite3
    from datetime import datetime, timedelta, timezone
    conn = sqlite3.connect(str(store.path))
    conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?",
                 ((datetime.now(timezone.utc) - timedelta(hours=3)).isoformat(), old.id))
    conn.commit(); conn.close()
    running = _ml_job(store, name="still-running")
    assert main(["--db", str(store.path), "archive", "--older-than", "1h",
                 "--yes"]) == 0
    assert old.id[:8] in capsys.readouterr().out
    assert store.get_job(old.id).archived is True
    assert store.get_job(running.id).archived is False  # non-terminal kept


def test_cloudctl_archive_needs_a_selector(db):
    store, capsys = db
    with pytest.raises(SystemExit):
        main(["--db", str(store.path), "archive", "--yes"])


def test_state_hides_manually_archived_jobs(tmp_path):
    from orchestrator.server import OrchestratorApp
    from orchestrator.server import DryRunBackend
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          owner_id="user:zbign", tick_seconds=60.0)
    job = app.store.create_job(MLJobSpec(prompt="go", model="glimmer-1.5"),
                               owner_id="user:zbign")
    app.store.update_status(job.id, JobStatus.PROVISIONING)
    app.store.update_status(job.id, JobStatus.RUNNING)
    app.store.update_status(job.id, JobStatus.SUCCEEDED)
    assert app.store.set_archived([job.id]) == [job.id]
    state = app.state()
    assert job.id not in [j["id"] for j in state["finished"]]
    assert job.id in [j["id"] for j in state["archived"]]
    assert job.id not in [j["id"] for j in state["agents"]]
    assert job.id in [j["id"] for j in state["archived_agents"]]


def test_cloudctl_resume_requeues_terminal_job(db):
    store, capsys = db
    job = _ml_job(store, name="resumable")
    store.update_status(job.id, JobStatus.PROVISIONING)
    store.update_status(job.id, JobStatus.RUNNING)
    store.update_status(job.id, JobStatus.FAILED, error="backend dropped")
    assert main(["--db", str(store.path), "resume", job.id]) == 0
    assert store.get_job(job.id).status is JobStatus.QUEUED
    assert store.get_job(job.id).error is None
    # non-terminal jobs cannot be requeued
    with pytest.raises(ValueError):
        main(["--db", str(store.path), "resume", job.id])


def test_cloudctl_wait_terminal(db):
    store, capsys = db
    job = _ml_job(store)
    store.update_status(job.id, JobStatus.PROVISIONING)
    store.update_status(job.id, JobStatus.RUNNING)
    store.update_status(job.id, JobStatus.SUCCEEDED)
    assert main(["--db", str(store.path), "wait", job.id, "--poll", "0.1"]) == 0
    assert "succeeded" in capsys.readouterr().out

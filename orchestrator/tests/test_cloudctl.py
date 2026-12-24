import json

import pytest

from orchestrator import JobStore
from orchestrator.agent.backends import BackendReply
from orchestrator.cloudctl.main import main
from orchestrator.ml import MLJobSpec
from orchestrator.schema import JobStatus
from orchestrator.server import OrchestratorApp
from orchestrator.agent.runtime import AgentRuntime
from orchestrator.notifications import Router
from agent_helpers import FakeSandbox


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

    # default: compact overview, not a dump
    assert main(["--db", str(store.path), "trace", job.id]) == 0
    out = capsys.readouterr().out
    assert "turns=1" in out and "parse_failures=0" in out
    assert "first I check the layout" not in out
    # a span shows the full reasoning + verbatim reply
    assert main(["--db", str(store.path), "trace", job.id, "--turn", "1"]) == 0
    out = capsys.readouterr().out
    assert "first I check the layout" in out
    assert '{"final": "done"}' in out

    assert main(["--db", str(store.path), "trace", job.id, "--format", "json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["trace"][0]["reasoning"] == "first I check the layout"
    assert record["trace"][0]["action"] == {"final": "done"}

    assert main(["--db", str(store.path), "trace", job.id, "--turn", "99"]) == 0
    assert "turn 1" not in capsys.readouterr().out


class _TraceBackend:
    """Replays (content, reasoning, prompt_tokens, completion_tokens)."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []

    def complete(self, messages, *, model=None, job_id=None):
        self.calls.append(list(messages))
        content, reasoning, prompt_tokens, completion_tokens = self._replies.pop(0)
        return BackendReply(content=content, reasoning=reasoning,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens)


def _trace_job(store, tmp_path):
    """A 4-turn job: allowed tool, discarded reply, disallowed tool, final."""
    replies = [
        (json.dumps({"tool": "report_status",
                     "args": {"message": "starting", "progress_pct": 10}}),
         "reasoning-one", 100, 20),
        ("not json at all, sorry", "reasoning-two", 150, 10),
        (json.dumps({"tool": "write_file",
                     "args": {"path": "x.py", "content": "print(1)"}}),
         "reasoning-three", 180, 15),
        (json.dumps({"final": "finished"}), "reasoning-four", 200, 5),
    ]
    runtime = AgentRuntime(
        store, Router(store), backend=_TraceBackend(replies),
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    job = store.create_job(
        MLJobSpec(prompt="do the thing", model="glimmer-1.5",
                  allowed_tools=("report_status",)),
        owner_id="operator", name="tracee")
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    return job


def test_cloudctl_trace_overview(db, tmp_path):
    store, capsys = db
    job = _trace_job(store, tmp_path)
    assert main(["--db", str(store.path), "trace", job.id]) == 0
    out = capsys.readouterr().out
    assert "tracee" in out and "succeeded" in out and "glimmer-1.5" in out
    assert "turns=4" in out
    assert "parse_failures=1" in out
    assert "disallowed_tool_attempts=1" in out
    assert "total_prompt_tokens=630" in out
    assert "total_completion_tokens=50" in out
    assert "context_tokens=200" in out
    # per-turn index: tool name, discarded marker, final
    assert "report_status" in out and "discarded" in out and "final" in out
    assert "reasoning-one" not in out  # overview is not a dump


def test_cloudctl_trace_turn_and_span(db, tmp_path):
    store, capsys = db
    job = _trace_job(store, tmp_path)
    # --turn: only that turn, full detail
    assert main(["--db", str(store.path), "trace", job.id, "--turn", "2"]) == 0
    out = capsys.readouterr().out
    assert "[turn 2]" in out and "reasoning-two" in out
    assert "not json at all, sorry" in out
    assert "reasoning-one" not in out and "reasoning-three" not in out
    assert "reasoning-four" not in out
    # --from/--to span
    assert main(["--db", str(store.path), "trace", job.id,
                 "--from", "3", "--to", "4"]) == 0
    out = capsys.readouterr().out
    assert "[turn 3]" in out and "[turn 4]" in out
    assert "reasoning-two" not in out and "reasoning-one" not in out
    # open-ended --from only
    assert main(["--db", str(store.path), "trace", job.id, "--from", "4"]) == 0
    out = capsys.readouterr().out
    assert "[turn 4]" in out and "[turn 3]" not in out


def test_cloudctl_trace_messages_slice(db, tmp_path):
    store, capsys = db
    job = _trace_job(store, tmp_path)
    # messages 1-2 are the seeded system + user prompts; the same span
    # also selects trace turns 1-2, but not the later disallowed attempt
    assert main(["--db", str(store.path), "trace", job.id,
                 "--messages", "--from", "1", "--to", "2"]) == 0
    out = capsys.readouterr().out
    assert "do the thing" in out
    assert "[turn 2]" in out
    assert "is not allowed" not in out
    # full conversation includes the disallowed-tool error
    assert main(["--db", str(store.path), "trace", job.id, "--messages"]) == 0
    out = capsys.readouterr().out
    assert "is not allowed" in out and "finished" in out


def test_cloudctl_trace_dump(db, tmp_path):
    store, capsys = db
    job = _trace_job(store, tmp_path)
    dest = tmp_path / "out" / "detail.txt"
    assert main(["--db", str(store.path), "trace", job.id,
                 "--from", "2", "--to", "2", "--dump", str(dest)]) == 0
    out = capsys.readouterr().out
    assert f"wrote {dest}" in out
    assert "reasoning-two" in dest.read_text()
    assert "reasoning-one" not in dest.read_text()
    # default path: traces/<job_id>.txt under the CWD
    monkeypatch_chdir = tmp_path / "cwd"
    monkeypatch_chdir.mkdir()
    import os
    cwd = os.getcwd()
    os.chdir(monkeypatch_chdir)
    try:
        assert main(["--db", str(store.path), "trace", job.id, "--dump"]) == 0
    finally:
        os.chdir(cwd)
    dumped = monkeypatch_chdir / "traces" / f"{job.id}.txt"
    assert dumped.is_file()
    assert "[turn 1]" in dumped.read_text() and "[turn 4]" in dumped.read_text()
    # --format json dumps JSON to an explicit path
    jdest = tmp_path / "detail.json"
    assert main(["--db", str(store.path), "trace", job.id,
                 "--format", "json", "--from", "1", "--to", "1",
                 "--dump", str(jdest)]) == 0
    record = json.loads(jdest.read_text())
    assert [e["turn"] for e in record["trace"]] == [1]
    assert record["trace"][0]["reasoning"] == "reasoning-one"


def test_cloudctl_trace_json_sliced(db, tmp_path):
    store, capsys = db
    job = _trace_job(store, tmp_path)
    assert main(["--db", str(store.path), "trace", job.id, "--format", "json",
                 "--from", "2", "--to", "3", "--messages"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert [e["turn"] for e in record["trace"]] == [2, 3]
    assert record["trace"][1]["action"]["tool"] == "write_file"
    assert record["trace"][0]["action"] is None
    # messages sliced by the same 1-based index bounds (messages 2-3)
    assert len(record["messages"]) == 2
    assert record["messages"][0]["content"] == "do the thing"


def test_cloudctl_trace_errors(db, tmp_path):
    store, capsys = db
    assert main(["--db", str(store.path), "trace", "no-such-job"]) == 1
    assert main(["--db", str(store.path), "trace", "no-such-job",
                 "--format", "json"]) == 1
    job = _ml_job(store)  # queued, no trace entries yet
    assert main(["--db", str(store.path), "trace", job.id]) == 1
    traced = _trace_job(store, tmp_path)
    assert main(["--db", str(store.path), "trace", traced.id,
                 "--from", "3", "--to", "2"]) == 2
    assert main(["--db", str(store.path), "trace", traced.id,
                 "--from", "0"]) == 2
    assert main(["--db", str(store.path), "trace", traced.id,
                 "--turn", "-1"]) == 2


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


def test_cloudctl_settings_round_trip(db):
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


def test_cloudctl_scheduler_start_stop_status(db):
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

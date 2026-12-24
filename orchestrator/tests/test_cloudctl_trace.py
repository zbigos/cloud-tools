"""``cloudctl trace``: the overview, spans of turns, messages, JSON and dumps."""

import json
from pathlib import Path

import pytest
from agent_helpers import PlainSandbox
from job_helpers import ml_job

from orchestrator import ChatMessage, Job, JobStatus, JobStore, MLJobSpec
from orchestrator.agent import AgentRuntime
from orchestrator.agent.backends import BackendReply
from orchestrator.cloudctl.main import main
from orchestrator.notifications import Router

Cli = tuple[JobStore, pytest.CaptureFixture[str]]


class _ReasoningBackend:
    def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                 job_id: str | None = None) -> BackendReply:
        return BackendReply(content='{"final": "done"}',
                            reasoning="first I check the layout")


def test_cloudctl_trace_text_and_json(db: Cli, tmp_path: Path) -> None:
    store, capsys = db
    runtime = AgentRuntime(
        store, Router(store), backend=_ReasoningBackend(),
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=PlainSandbox, agents_root=tmp_path / "agents")
    job = ml_job(store)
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

    def __init__(self, replies: list[tuple[str, str, int, int]]) -> None:
        self._replies = list(replies)
        self.calls: list[list[ChatMessage]] = []

    def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                 job_id: str | None = None) -> BackendReply:
        self.calls.append(list(messages))
        content, reasoning, prompt_tokens, completion_tokens = self._replies.pop(0)
        return BackendReply(content=content, reasoning=reasoning,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens)


def _trace_job(store: JobStore, tmp_path: Path) -> Job:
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
        sandbox_factory=PlainSandbox, agents_root=tmp_path / "agents")
    job = store.create_job(
        MLJobSpec(prompt="do the thing", model="glimmer-1.5",
                  allowed_tools=("report_status",)),
        owner_id="operator", name="tracee")
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    return job


def test_cloudctl_trace_overview(db: Cli, tmp_path: Path) -> None:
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


def test_cloudctl_trace_turn_and_span(db: Cli, tmp_path: Path) -> None:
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


def test_cloudctl_trace_messages_slice(db: Cli, tmp_path: Path) -> None:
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


def test_cloudctl_trace_dump(db: Cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    assert main(["--db", str(store.path), "trace", job.id, "--dump"]) == 0
    dumped = tmp_path / "cwd" / "traces" / f"{job.id}.txt"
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


def test_cloudctl_trace_json_sliced(db: Cli, tmp_path: Path) -> None:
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


def test_cloudctl_trace_errors(db: Cli, tmp_path: Path) -> None:
    store, capsys = db
    assert main(["--db", str(store.path), "trace", "no-such-job"]) == 1
    assert main(["--db", str(store.path), "trace", "no-such-job",
                 "--format", "json"]) == 1
    job = ml_job(store)  # queued, no trace entries yet
    assert main(["--db", str(store.path), "trace", job.id]) == 1
    traced = _trace_job(store, tmp_path)
    assert main(["--db", str(store.path), "trace", traced.id,
                 "--from", "3", "--to", "2"]) == 2
    assert main(["--db", str(store.path), "trace", traced.id,
                 "--from", "0"]) == 2
    assert main(["--db", str(store.path), "trace", traced.id,
                 "--turn", "-1"]) == 2

"""The turn loop: running actions, keeping the history, and ending a run."""

from __future__ import annotations

import json
from pathlib import Path

from agent_helpers import make_runtime, ml_job, scripted_runtime
from orchestrator.agent.backends import BackendReply, ScriptedBackend
from orchestrator.ml import ChatMessage
from orchestrator.schema import JobStatus
from orchestrator.store import JobStore


def test_agent_writes_exec_reports_and_finishes(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "starting work", "progress_pct": 10}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "hello.py", "content": "print('hi from sandbox')\n"}}),
        json.dumps({"tool": "exec", "args": {"command": "python3 hello.py"}}),
        json.dumps({"final": "rendered and verified"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store)
    done = runtime.run(job.id)

    assert done.status is JobStatus.SUCCEEDED
    assert (tmp_path / "agents" / job.id / "workspace" / "hello.py").exists()
    ctx = store.get_ml_context(job.id)
    assert ctx.summary == "rendered and verified"
    assert ctx.state["status_reports"][0]["message"] == "starting work"
    assert done.progress_pct == 10
    events = [n.event for n in store.list_notifications(limit=20)]
    assert "agent_status" in events
    # system + user seeded, then one assistant/tool pair per turn
    assert [m.role for m in ctx.messages[:2]] == ["system", "user"]
    assert backend.calls[0][1].content == "do a thing"


def test_history_stores_canonical_actions_not_raw_reply(tmp_path: Path) -> None:
    # Raw generations carry control tokens / prompt echoes; storing them
    # makes the model imitate the noise. History must hold clean JSON.
    replies = [
        ' to=self< |message|>thinking aloud...< |start|>assistant to=user< |message|>'
        + json.dumps({"tool": "report_status",
                      "args": {"message": "hi", "progress_pct": 1}}) + "< |eot|>",
        "no json here at all, sorry",
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    assistant = [m.content for m in store.get_ml_context(job.id).messages
                 if m.role == "assistant"]
    assert assistant[0] == json.dumps({"tool": "report_status",
                                       "args": {"message": "hi", "progress_pct": 1}})
    assert assistant[1] == "[reply discarded: not a single JSON action]"
    parse_errors = [m.content for m in store.get_ml_context(job.id).messages
                    if m.role == "tool" and m.name == "parse"]
    assert "no JSON object found" in parse_errors[0]


def test_agent_invalid_json_gets_error_and_recovers(tmp_path: Path) -> None:
    store, backend, runtime = scripted_runtime(tmp_path, ["not json at all",
                                                  json.dumps({"final": "ok"})])
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    roles = [m.role for m in store.get_ml_context(done.id).messages]
    assert roles.count("tool") == 1  # the parse-error feedback


def test_agent_disallowed_tool_is_rejected(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "write_file", "args": {"path": "nope.txt", "content": "x"}}),
        json.dumps({"final": "accepted the restriction"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store, allowed_tools=("exec",))
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    assert not (tmp_path / "agents" / job.id / "workspace" / "nope.txt").exists()


def test_agent_path_escape_is_rejected(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "write_file", "args": {"path": "../evil.txt", "content": "x"}}),
        json.dumps({"final": "stayed inside"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    assert not (tmp_path / "agents" / done.id / "evil.txt").exists()


def test_agent_max_turns_fails(tmp_path: Path) -> None:
    replies = [json.dumps({"tool": "exec", "args": {"command": "true"}})] * 3
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store, max_turns=2)
    done = runtime.run(job.id)
    assert done.status is JobStatus.FAILED
    assert "max_turns" in (done.error or "")


def test_agent_resumes_from_existing_context(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    job = ml_job(store)
    store.append_message(job.id, ChatMessage("system", "custom system"))
    store.append_message(job.id, ChatMessage("user", "custom prompt"))
    backend = ScriptedBackend([json.dumps({"final": "resumed"})])
    runtime = make_runtime(store, backend, tmp_path)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    # no re-seeding: the backend saw exactly the two pre-existing messages
    assert len(backend.calls[0]) == 2
    assert backend.calls[0][0].content == "custom system"


def test_runtime_records_raw_replies_and_reasoning_in_trace(tmp_path: Path) -> None:
    class ReasoningBackend:
        def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                     job_id: str | None = None) -> BackendReply:
            return BackendReply(content='{"final": "done"}',
                                reasoning="first I check the layout")

    store = JobStore(tmp_path / "jobs.db")
    runtime = make_runtime(store, ReasoningBackend(), tmp_path)
    job = ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    trace = store.get_ml_context(job.id).state["trace"]
    assert len(trace) == 1 and trace[0]["turn"] == 1
    assert trace[0]["reasoning"] == "first I check the layout"
    assert trace[0]["reply"] == '{"final": "done"}'
    assert trace[0]["action"] == {"final": "done"}


def test_runtime_records_real_context_tokens(tmp_path: Path) -> None:
    class UsageBackend:
        def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                     job_id: str | None = None) -> BackendReply:
            return BackendReply(content='{"final": "done"}', prompt_tokens=98765)

    store = JobStore(tmp_path / "jobs.db")
    runtime = make_runtime(store, UsageBackend(), tmp_path)
    job = ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    assert store.get_ml_context(job.id).state["context_tokens"] == 98765

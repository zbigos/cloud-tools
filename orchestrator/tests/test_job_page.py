"""The page and the API of one agent job, and queueing and cancelling jobs through the forms."""

import html
import json
from datetime import datetime, timedelta, timezone

from agent_helpers import PlainSandbox
from web_client import req

from orchestrator import ChatMessage, CPUJobSpec, JobStatus, MLJobSpec
from orchestrator.agent import AgentRuntime
from orchestrator.agent.backends import BackendReply
from orchestrator.notifications import Router
from orchestrator.server import OrchestratorApp
from orchestrator.web.formatting import _elapsed, _pretty


def test_elapsed_formatting() -> None:
    start = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
    assert _elapsed(start + timedelta(seconds=45), start) == "45s"
    assert _elapsed(start + timedelta(minutes=12, seconds=3), start) == "12m 03s"
    assert _elapsed(start + timedelta(hours=1, minutes=2), start) == "1h 02m"
    assert _elapsed(None, start) == "—"


def test_pretty_decodes_json_escapes_and_indents() -> None:
    pretty = _pretty(r'{"final": "P\u0105czki: \nnext line"}')
    assert "Pączki:" in pretty  # unicode escapes decoded
    assert "\n  \"final\"" in pretty  # indented JSON
    assert _pretty("plain prose") == "plain prose"
    assert _pretty('{"not": "pretty"} extra') == '{"not": "pretty"} extra'


def test_job_page_shows_reasoning_trace(client: tuple[OrchestratorApp, int]) -> None:
    app, port = client

    class _Backend:
        def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                     job_id: str | None = None) -> BackendReply:
            return BackendReply(content='{"final": "done"}',
                                reasoning="checking the layout first")

    runtime = AgentRuntime(
        app.store, Router(app.store), backend=_Backend(),
        transition=lambda jid, st, **kw: app.store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: app.store.set_progress(jid, pct),
        sandbox_factory=PlainSandbox, agents_root="/tmp")
    job = app.store.create_job(
        MLJobSpec(prompt="go", model="glimmer-1.5"), owner_id="user:zbign")
    runtime.run(job.id)
    status, body = req(port, "GET", f"/job/{job.id}")
    assert status == 200
    text = html.unescape(body.decode())
    assert '<details open class="trace-box">' in body.decode()
    assert "Reasoning trace" in text
    assert "checking the layout first" in text
    assert '"final": "done"' in text


def test_ml_job_inspection_page_shows_input_trajectory_output(client: tuple[OrchestratorApp, int]) -> None:
    app, port = client
    job = app.store.create_job(
        MLJobSpec(prompt="What animal?", model="glimmer-1.5",
                  system_prompt="be brief", max_turns=4),
        owner_id="user:zbign", name="animal-inspect")
    app.store.append_message(job.id, ChatMessage("system", "be brief"))
    app.store.append_message(job.id, ChatMessage("user", "What animal?"))
    app.store.append_message(job.id, ChatMessage(
        "assistant", '{"tool": "report_status", "args": {"message": "thinking"}}'))
    app.store.append_message(job.id, ChatMessage(
        "tool", '{"ok": true}', name="report_status"))
    ctx = app.store.get_ml_context(job.id)
    ctx.state["status_reports"] = [{"at": "2026-12-20T10:00:00+00:00",
                                    "progress_pct": 50, "message": "thinking"}]
    ctx.summary = "I'd be a fox."
    app.store.set_ml_context(job.id, ctx)

    status, body = req(port, "GET", f"/job/{job.id}")
    assert status == 200
    text = body.decode()
    for expected in ("What animal?", "be brief", "thinking",
                     "I&#x27;d be a fox.",  # html.escape of the apostrophe
                     "Trajectory", "Input", "Output", "animal-inspect"):
        assert expected in text, expected
    status, body = req(port, "GET", f"/api/job/{job.id}")
    assert status == 200
    payload = json.loads(body)
    assert payload["job"]["name"] == "animal-inspect"
    assert payload["context"]["summary"] == "I'd be a fox."
    assert len(payload["context"]["messages"]) == 4


def test_ml_job_inspection_page_404s_for_unknown_or_cpu(client: tuple[OrchestratorApp, int]) -> None:
    app, port = client
    assert req(port, "GET", "/job/does-not-exist")[0] == 404
    cpu_job = app.store.create_job(
        CPUJobSpec(shape="cpu3c-2", image="python:3.12-slim", command="true"),
        owner_id="user:zbign")
    assert req(port, "GET", f"/job/{cpu_job.id}")[0] == 404


def test_new_ml_job_via_form_and_cancel(client: tuple[OrchestratorApp, int]) -> None:
    app, port = client
    assert req(port, "POST", "/action/new-ml-job",
                {"prompt": "Write a spec.", "model": "glimmer-1.5"})[0] == 303
    jobs = app.store.list_jobs()
    assert len(jobs) == 1
    assert isinstance(jobs[0].spec, MLJobSpec) and jobs[0].spec.prompt == "Write a spec."
    assert req(port, "POST", "/action/cancel-job", {"job_id": jobs[0].id})[0] == 303
    assert app.store.get_job(jobs[0].id).status is JobStatus.CANCELLED

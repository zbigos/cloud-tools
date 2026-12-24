import http.client
import json
import threading
import urllib.parse

import pytest

from orchestrator import MLJobSpec, JobStatus, LifetimeMode, JobStore
from orchestrator.web.formatting import _elapsed, _pretty
from orchestrator.web.pages import render_dashboard
from orchestrator.server import DryRunBackend, OrchestratorApp, make_server


@pytest.fixture
def app(tmp_path):
    return OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                           owner_id="user:zbign", tick_seconds=60.0)


@pytest.fixture
def client(app):
    server = make_server(app, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield app, server.server_address[1]
    server._stop.set()
    server.shutdown()
    server.server_close()


def _req(port, method, path, form=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    body = urllib.parse.urlencode(form) if form is not None else None
    conn.request(method, path, body=body,
                 headers={"Content-Type": "application/x-www-form-urlencoded"} if body else {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def _succeed_ml_job(app, prompt="Do the thing."):
    job = app.store.create_job(
        MLJobSpec(prompt=prompt, model="glimmer-1.5-1.8Mctx"), owner_id="user:zbign")
    app.store.update_status(job.id, JobStatus.PROVISIONING)
    app.store.update_status(job.id, JobStatus.RUNNING)
    app.store.update_status(job.id, JobStatus.SUCCEEDED)
    return app.store.get_job(job.id)


def _backdate(app, job_id, hours):
    import sqlite3
    from datetime import datetime, timedelta, timezone
    conn = sqlite3.connect(str(app.store.path))
    conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?",
                 ((datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(), job_id))
    conn.commit()
    conn.close()


def test_archive_threshold_default_and_set(app):
    assert app.archive_threshold_h() == 24.0
    app.set_archive_threshold_h(48)
    assert app.archive_threshold_h() == 48.0
    with pytest.raises(ValueError):
        app.set_archive_threshold_h(0)


def test_archive_splits_finished_and_agents(client):
    app, port = client
    fresh = _succeed_ml_job(app, "fresh job")
    old = _succeed_ml_job(app, "old job")
    queued = app.store.create_job(
        MLJobSpec(prompt="still queued", model="glimmer-1.5-1.8Mctx"),
        owner_id="user:zbign")
    _backdate(app, old.id, 25)
    _backdate(app, queued.id, 72)  # non-terminal: must never archive

    status, body = _req(port, "GET", "/api/state")
    assert status == 200
    state = json.loads(body)
    assert state["archive_threshold_h"] == 24.0
    assert [j["id"] for j in state["finished"]] == [fresh.id]
    assert [j["id"] for j in state["archived"]] == [old.id]
    assert [j["id"] for j in state["agents"]] == [fresh.id, queued.id]
    assert [j["id"] for j in state["archived_agents"]] == [old.id]

    status, body = _req(port, "GET", "/archive")
    assert status == 200
    text = body.decode()
    assert "Archive" in text and old.name in text
    assert fresh.name not in text and queued.name not in text

    status, body = _req(port, "GET", "/")
    text = body.decode()
    assert "Archive" in text  # nav link + control
    assert old.name not in text and fresh.name in text


def test_archive_threshold_post(client):
    app, port = client
    status, _ = _req(port, "POST", "/action/archive-threshold", {"hours": "72"})
    assert status == 303
    assert app.archive_threshold_h() == 72.0


def test_elapsed_formatting():
    from datetime import datetime, timedelta, timezone
    start = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
    assert _elapsed(start + timedelta(seconds=45), start) == "45s"
    assert _elapsed(start + timedelta(minutes=12, seconds=3), start) == "12m 03s"
    assert _elapsed(start + timedelta(hours=1, minutes=2), start) == "1h 02m"
    assert _elapsed(None, start) == "—"


def test_pretty_decodes_json_escapes_and_indents():
    pretty = _pretty(r'{"final": "P\u0105czki: \nnext line"}')
    assert "Pączki:" in pretty  # unicode escapes decoded
    assert "\n  \"final\"" in pretty  # indented JSON
    assert _pretty("plain prose") == "plain prose"
    assert _pretty('{"not": "pretty"} extra') == '{"not": "pretty"} extra'


def test_job_page_shows_reasoning_trace(client):
    app, port = client
    from orchestrator.agent.backends import BackendReply
    from orchestrator.agent.runtime import AgentRuntime
    from orchestrator.notifications import Router
    from agent_helpers import FakeSandbox

    class _Backend:
        def complete(self, messages, *, model=None, job_id=None):
            return BackendReply(content='{"final": "done"}',
                                reasoning="checking the layout first")

    runtime = AgentRuntime(
        app.store, Router(app.store), backend=_Backend(),
        transition=lambda jid, st, **kw: app.store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: app.store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root="/tmp")
    job = app.store.create_job(
        MLJobSpec(prompt="go", model="glimmer-1.5"), owner_id="user:zbign")
    runtime.run(job.id)
    status, body = _req(port, "GET", f"/job/{job.id}")
    assert status == 200
    import html as _html
    text = _html.unescape(body.decode())
    assert '<details open class="trace-box">' in body.decode()
    assert "Reasoning trace" in text
    assert "checking the layout first" in text
    assert '"final": "done"' in text


def test_dashboard_renders_tables_and_controls(client):
    _, port = client
    status, body = _req(port, "GET", "/")
    assert status == 200
    text = body.decode()
    for heading in ("Orchestrator", "Pods", "Pending (queued)", "Active", "Recently finished",
                    "Kick off a pod", "Queue a new ML job"):
        assert heading in text
    status, body = _req(port, "GET", "/api/state")
    assert status == 200
    state = json.loads(body)
    assert state["scheduler_running"] is False and state["auto_pod_creation"] is False
    assert state["dry_run"] is True


def test_manual_kickoff_assigns_pending_and_scheduler_provisions(client):
    app, port = client
    job = app.store.create_job(
        MLJobSpec(prompt="Do the thing.", model="glimmer-1.5-1.8Mctx"), owner_id="user:zbign")
    assert _req(port, "POST", "/action/kickoff-pod",
                {"model": "glimmer-1.5-1.8Mctx", "shape": "gpu:NVIDIA B300 SXM6 AC",
                 "lifetime": "terminate_when_done", "max_jobs": "4"})[0] == 303
    assert app.store.get_job(job.id).pod_key == "glimmer-1.5-1.8Mctx:1"
    # scheduler stopped: pod stays provisioning
    app.tick()
    assert app.store.get_pod("glimmer-1.5-1.8Mctx:1").status.value == "provisioning"
    _req(port, "POST", "/action/scheduler", {"value": "start"})
    app.tick()
    assert app.store.get_job(job.id).status is JobStatus.RUNNING
    assert app.store.get_pod("glimmer-1.5-1.8Mctx:1").status.value == "running"
    assert app.store.get_pod("glimmer-1.5-1.8Mctx:1").instance_id == "dryrun-glimmer-1.5-1.8Mctx:1"
    # finishing the job retires a TERMINATE_WHEN_DONE pod on the next tick
    app.store.update_status(job.id, JobStatus.SUCCEEDED)
    app.tick()
    assert app.store.get_pod("glimmer-1.5-1.8Mctx:1").status.value == "terminated"


def test_auto_pod_creation_only_when_allowed(tmp_path):
    from orchestrator.cpu_jobs.discover import ExternalPod
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          discover=lambda: [ExternalPod(
                              instance_id="real-720k", name="podctl-glimmer-1.5-720kctx",
                              status="running", shape="gpu:NVIDIA A40",
                              model="glimmer-1.5-720kctx", cost_per_hr=0.59,
                              provider="runpod")])
    job = app.store.create_job(
        MLJobSpec(prompt="p", model="glimmer-1.5-720kctx"), owner_id="user:zbign")
    app.set_scheduler_running(True)
    app.tick()  # auto off: nothing happens
    assert app.store.get_job(job.id).pod_key is None
    app.set_auto_pod_creation(True)
    app.tick()  # adopts the running external pod; creates nothing
    assert app.store.get_job(job.id).pod_key == "glimmer-1.5-720kctx:1"
    assert app.store.get_job(job.id).status is JobStatus.RUNNING
    assert app.store.get_pod("glimmer-1.5-720kctx:1").instance_id == "real-720k"


def test_ml_job_waits_when_nothing_serves_its_model(tmp_path):
    # No managed pod, no discovered instance: the job stays queued instead
    # of getting a fabricated pod record. Instances exist independently.
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          discover=lambda: [])
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    job = app.store.create_job(
        MLJobSpec(prompt="p", model="glimmer-1.5-720kctx"), owner_id="user:zbign")
    app.tick()
    assert app.store.get_job(job.id).pod_key is None
    assert app.store.get_job(job.id).status is JobStatus.QUEUED
    assert app.store.list_pods() == []


def test_ml_job_inspection_page_shows_input_trajectory_output(client):
    app, port = client
    from orchestrator.ml import ChatMessage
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

    status, body = _req(port, "GET", f"/job/{job.id}")
    assert status == 200
    text = body.decode()
    for expected in ("What animal?", "be brief", "thinking",
                     "I&#x27;d be a fox.",  # html.escape of the apostrophe
                     "Trajectory", "Input", "Output", "animal-inspect"):
        assert expected in text, expected
    status, body = _req(port, "GET", f"/api/job/{job.id}")
    assert status == 200
    payload = json.loads(body)
    assert payload["job"]["name"] == "animal-inspect"
    assert payload["context"]["summary"] == "I'd be a fox."
    assert len(payload["context"]["messages"]) == 4


def test_ml_job_inspection_page_404s_for_unknown_or_cpu(client):
    app, port = client
    assert _req(port, "GET", "/job/does-not-exist")[0] == 404
    from orchestrator.cpu import CPUJobSpec
    cpu_job = app.store.create_job(
        CPUJobSpec(shape="cpu3c-2", image="python:3.12-slim", command="true"),
        owner_id="user:zbign")
    assert _req(port, "GET", f"/job/{cpu_job.id}")[0] == 404


def test_no_terminate_pod_survives_job_completion(client):
    app, _ = client
    app.set_scheduler_running(True)
    pod = app.kick_off_pod(model="glimmer-1.5", shape="gpu:NVIDIA A40",
                           lifetime=LifetimeMode.NO_TERMINATE)
    job = app.store.create_job(MLJobSpec(prompt="chat", model="glimmer-1.5"), owner_id="user:zbign")
    app.store.assign_pod(job.id, pod.pod_key)
    app.tick()
    app.store.update_status(job.id, JobStatus.SUCCEEDED)
    app.tick()
    assert app.store.get_pod(pod.pod_key).status.value == "running"  # NO_TERMINATE stays up


def test_new_ml_job_via_form_and_cancel(client):
    app, port = client
    assert _req(port, "POST", "/action/new-ml-job",
                {"prompt": "Write a spec.", "model": "glimmer-1.5"})[0] == 303
    jobs = app.store.list_jobs()
    assert len(jobs) == 1 and jobs[0].spec.prompt == "Write a spec."
    assert _req(port, "POST", "/action/cancel-job", {"job_id": jobs[0].id})[0] == 303
    assert app.store.get_job(jobs[0].id).status is JobStatus.CANCELLED


def test_unknown_action_is_400(client):
    _, port = client
    assert _req(port, "POST", "/action/nope", {})[0] == 400
    assert _req(port, "GET", "/nope")[0] == 404


def test_external_pods_shown_read_only(tmp_path):
    from orchestrator.cpu_jobs.discover import ExternalPod
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), discover=lambda: [
        ExternalPod(instance_id="abc123", name="podctl-glimmer-1.5", status="running",
                    shape="gpu:NVIDIA A40", model="glimmer-1.5", cost_per_hr=0.59,
                    provider="runpod")])
    assert app.state()["external_pods"][0]["instance_id"] == "abc123"
    assert "(unmanaged)" in render_dashboard(app)


def test_managed_pod_not_duplicated_as_external(tmp_path):
    # A provisioned managed pod also appears in podctl's list; show it once.
    from orchestrator.cpu_jobs.discover import ExternalPod
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), discover=lambda: [
        ExternalPod(instance_id="inst-1", name="podctl-x", status="running",
                    shape="gpu:NVIDIA A40", model="glimmer-1.5", cost_per_hr=0.59,
                    provider="runpod")])
    pod = app.store.create_pod(__import__("orchestrator").PodSpec(
        model="glimmer-1.5", shape="gpu:NVIDIA A40"), owner_id="user:zbign")
    app.store.attach_pod_instance(pod.pod_key, "inst-1", provider="runpod")
    state = app.state()
    assert state["external_pods"] == []
    assert state["pods"][0]["instance_id"] == "inst-1"


def test_pod_cost_uses_shape_rate(client):
    app, _ = client
    pod = app.store.create_pod(
        __import__("orchestrator").PodSpec(model="glimmer-1.5-8.7Mctx",
                                            shape="gpu:NVIDIA B300 SXM6 AC"),
        owner_id="user:zbign")
    state = app.state()
    entry = next(p for p in state["pods"] if p["pod_key"] == pod.pod_key)
    assert entry["rate_per_hr"] == 9.29
    assert entry["cost"] is not None and entry["cost"] < 0.01  # just created


def test_terminated_pods_hidden_from_state_and_dashboard(client):
    from orchestrator.pods import PodStatus
    app, _ = client
    pod = app.store.create_pod(
        __import__("orchestrator").PodSpec(model="glimmer-1.5-720kctx",
                                            shape="gpu:NVIDIA L40S"),
        owner_id="user:zbign")
    app.store.attach_pod_instance(pod.pod_key, "dryrun-x", provider="dryrun")
    app.store.update_pod_status(pod.pod_key, PodStatus.TERMINATED)
    assert all(p["pod_key"] != pod.pod_key for p in app.state()["pods"])
    assert pod.pod_key not in render_dashboard(app)
    # The record itself is kept in the DB for history.
    assert app.store.get_pod(pod.pod_key).status is PodStatus.TERMINATED


def test_managed_pod_priced_from_live_instance(tmp_path):
    # An adopted pod on an A40 bills $0.59/hr from when the instance
    # started, not from the catalogue (no A40 rate) or adoption time.
    from datetime import datetime, timedelta, timezone
    from orchestrator.cpu_jobs.discover import ExternalPod
    started = datetime.now(timezone.utc) - timedelta(hours=2)
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), discover=lambda: [
        ExternalPod(instance_id="inst-9", name="podctl-glimmer-1.5-720kctx",
                    status="running", shape="gpu:NVIDIA A40",
                    model="glimmer-1.5-720kctx", cost_per_hr=0.59,
                    provider="runpod", created_at=started)])
    pod = app.store.create_pod(
        __import__("orchestrator").PodSpec(model="glimmer-1.5-720kctx",
                                            shape="gpu:NVIDIA A40"),
        owner_id="user:zbign")
    app.store.attach_pod_instance(pod.pod_key, "inst-9", provider="runpod")
    entry = next(p for p in app.state()["pods"] if p["pod_key"] == pod.pod_key)
    assert entry["rate_per_hr"] == 0.59
    assert 1.0 < entry["cost"] < 1.2  # ~2 hours at $0.59/hr


def test_shape_rate_includes_a40():
    from orchestrator.catalog import shape_rate_per_hr
    assert shape_rate_per_hr("gpu:NVIDIA A40") == 0.59

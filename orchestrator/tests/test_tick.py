"""The scheduler keeps going: failing stages, stuck pods, waiting parents."""

import http.client
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import pytest
from agent_helpers import FakeSandbox

from orchestrator import ChatMessage, Job, JobStatus, JobStore, MLJobSpec, Pod, PodSpec
from orchestrator.agent.backends import BackendReply
from orchestrator.agent.runtime import AgentRuntime
from orchestrator.heartbeat import TICK_KEY
from orchestrator.web.pages import render_dashboard
from orchestrator.server import OrchestratorApp, make_server


@pytest.fixture
def app(tmp_path: Path) -> OrchestratorApp:
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), discover=lambda: [], tick_seconds=0.01)
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    return app


@pytest.fixture
def port(app: OrchestratorApp) -> Iterator[int]:
    server = make_server(app, port=0)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield server.server_port
    server._stop.set()  # type: ignore[attr-defined]
    server.shutdown()
    server.server_close()


def _wait(done: Callable[[], object], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def _ml_job(app: OrchestratorApp, model: str = "glimmer-1.5") -> Job:
    return app.store.create_job(MLJobSpec(prompt="p", model=model), owner_id="o")


def _pod_state(app: OrchestratorApp, job: Job) -> str:
    key = app.store.get_job(job.id).pod_key
    return app.store.get_pod(key).status.value if key else "none"


def test_a_failing_stage_does_not_stop_the_scheduler(app: OrchestratorApp, port: int,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    failures = [sqlite3.OperationalError("database is locked")]
    real = app.store.list_pods

    def list_pods(**kwargs: object) -> object:
        if failures:
            raise failures.pop()
        return real(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(app.store, "list_pods", list_pods)
    job = _ml_job(app)
    app.kick_off_pod(model="glimmer-1.5", shape="gpu:X")
    _wait(lambda: app.store.get_job(job.id).status is JobStatus.RUNNING)
    problem = app.heartbeat.state()["last_error"]
    assert problem and "database is locked" in problem["error"]
    assert "database is locked" in render_dashboard(app)


def test_the_thread_survives_even_if_everything_fails(app: OrchestratorApp, port: int,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    ticks: list[int] = []

    def tick() -> None:
        ticks.append(1)
        raise RuntimeError("boom")

    monkeypatch.setattr(app, "tick", tick)
    _wait(lambda: len(ticks) > 2)


def test_one_bad_job_does_not_hold_up_the_others(app: OrchestratorApp, monkeypatch: pytest.MonkeyPatch) -> None:
    bad, good = _ml_job(app), _ml_job(app)
    app.kick_off_pod(model="glimmer-1.5", shape="gpu:X")
    real = app._transition

    def transition(job_id: str, status: JobStatus, *, error: str | None = None, exit_code: int | None = None) -> Job:
        if job_id == bad.id:
            raise RuntimeError("bad row")
        return real(job_id, status, error=error, exit_code=exit_code)

    monkeypatch.setattr(app, "_transition", transition)
    app.tick()
    assert app.store.get_job(good.id).status is JobStatus.RUNNING


def test_a_silent_scheduler_is_not_shown_as_running(app: OrchestratorApp) -> None:
    app.tick()
    assert "<b>RUNNING</b>" in render_dashboard(app) and not app.state()["heartbeat"]["stale"]
    app.store.set_setting(TICK_KEY, (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat())
    assert "NOT RESPONDING, last seen 5m" in render_dashboard(app) and app.state()["heartbeat"]["stale"]


def test_a_requeued_job_leaves_its_dead_pod(app: OrchestratorApp) -> None:
    job = _ml_job(app)
    app.kick_off_pod(model="glimmer-1.5", shape="gpu:X")
    app.tick()
    app.store.update_status(job.id, JobStatus.FAILED)
    app.tick()
    assert _pod_state(app, job) == "terminated"
    app.store.requeue(job.id)
    assert _pod_state(app, job) == "none"
    app.tick()
    assert app.store.get_job(job.id).status is JobStatus.QUEUED
    app.kick_off_pod(model="glimmer-1.5", shape="gpu:X")
    app.tick()
    assert app.store.get_job(job.id).status is JobStatus.RUNNING and _pod_state(app, job) == "running"


def test_a_job_queued_on_a_dead_pod_gets_another(app: OrchestratorApp) -> None:
    first, stuck = _ml_job(app), _ml_job(app)
    dead = app.kick_off_pod(model="glimmer-1.5", shape="gpu:X", max_jobs=1)
    app.terminate_pod(dead.pod_key)
    with sqlite3.connect(app.store.path) as conn:  # as older versions left it
        conn.execute("UPDATE jobs SET pod_key=? WHERE id=?", (dead.pod_key, stuck.id))
    app.kick_off_pod(model="glimmer-1.5", shape="gpu:X")
    app.tick()
    assert app.store.get_job(stuck.id).status is JobStatus.RUNNING and _pod_state(app, stuck) == "running"
    assert first.id != stuck.id


def test_subscribers_only_hear_about_changes(app: OrchestratorApp, monkeypatch: pytest.MonkeyPatch) -> None:
    job = _ml_job(app)
    app.store.update_status(job.id, JobStatus.PROVISIONING)
    pod = app.store.create_pod(PodSpec(model="glimmer-1.5", shape="s"), owner_id="o")
    app.store.assign_pod(job.id, pod.pod_key)

    def not_yet(pod: Pod) -> str:
        raise RuntimeError("no instance yet")

    monkeypatch.setattr(app.backend, "provision", not_yet)
    for _ in range(5):
        app.tick()
    assert app.store.list_notifications(job_id=job.id) == []


def test_a_parent_waiting_for_its_child_leaves_it_the_slot(app: OrchestratorApp, tmp_path: Path) -> None:
    """max_in_flight_ml is 1, and the pod has a single slot as well."""
    class Backend:
        def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                     job_id: str | None = None) -> BackendReply:
            assert job_id
            if app.store.get_job(job_id).parent_job_id:
                return BackendReply('{"final": "child done"}')
            children = app.store.children(job_id)
            if not children:
                spec = {"prompt": "c", "model": "glimmer-1.5"}
                return BackendReply(json.dumps({"tool": "spawn_ml_job", "args": {"spec": spec}}))
            if children[0].is_terminal:
                return BackendReply('{"final": "ok"}')
            args = {"job_id": children[0].id, "wait_s": 0.02, "n": time.time()}
            return BackendReply(json.dumps({"tool": "job_status", "args": args}))

    app.agent_runtime = AgentRuntime(app.store, app.router, backend=Backend(), transition=app._transition,
                                     sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    parent = _ml_job(app)
    app.kick_off_pod(model="glimmer-1.5", shape="gpu:X", max_jobs=1)

    def done() -> bool:
        app.tick()
        return app.store.get_job(parent.id).is_terminal

    _wait(done)
    assert [j.status for j in app.store.list_jobs()] == [JobStatus.SUCCEEDED] * 2


@pytest.mark.parametrize(("method", "path", "form"), [
    ("GET", "/api/notifications?limit=abc", None),
    ("GET", "/api/notifications?limit=-1", None),
    ("POST", "/action/scheduler", {}),
    ("POST", "/action/scheduler", {"value": "maybe"}),
    ("POST", "/action/auto_pod_creation", {}),
    ("POST", "/action/cancel-job", {}),
    ("POST", "/action/cancel-job", {"job_id": "nope"}),
    ("POST", "/action/new-cpu-job", {"shape": "s"}),
    ("POST", "/action/new-ml-job", {"prompt": "p", "model": "m", "max_turns": "many"}),
    ("POST", "/action/kickoff-pod", {"model": "m", "shape": "s", "lifetime": "forever"}),
    ("POST", "/action/archive-threshold", {"hours": "nan"}),
    ("POST", "/action/retry-notification", {"notification_id": "x"}),
])
def test_malformed_requests_get_a_400(app: OrchestratorApp, port: int, method: str, path: str,
                                      form: dict[str, str] | None) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, body=urlencode(form) if form is not None else None)
    assert conn.getresponse().status == 400
    conn.close()
    assert app.scheduler_running() and app.auto_pod_creation() and app.store.list_jobs() == []

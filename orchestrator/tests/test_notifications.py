"""Who is told about which event, and what happens when that fails."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from orchestrator import CPUJobSpec, JobStore
from orchestrator.notifications import Channel, Event, Router, Subscriber
from orchestrator.schema import JobKind
from orchestrator.server import OrchestratorApp


@pytest.fixture
def store(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "jobs.db")


@pytest.fixture
def router(store: JobStore) -> Router:
    return Router(store)


def test_emit_records_and_marks_sent_with_no_subscribers(router: Router) -> None:
    n = router.emit(Event.JOB_QUEUED, "hello", kind=JobKind.CPU)
    assert n.status == "sent" and n.deliveries == ()
    assert [x.id for x in router.store.list_notifications()] == [n.id]


def test_chat_subscriber_appends_jsonl(router: Router, tmp_path: Path) -> None:
    target = tmp_path / "chat.jsonl"
    router.add_subscriber(name="chatty", channel=Channel.CHAT, target=str(target))
    router.emit(Event.JOB_STATUS, "job -> running", kind=JobKind.CPU,
                payload={"status": "running"})
    lines = target.read_text().strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["event"] == "job_status"


def test_event_and_kind_filters(router: Router, tmp_path: Path) -> None:
    target = tmp_path / "chat.jsonl"
    router.add_subscriber(name="cpu-only", channel=Channel.CHAT, target=str(target),
                          events=(Event.JOB_STATUS,), kinds=("cpu",))
    router.emit(Event.JOB_QUEUED, "queued", kind=JobKind.CPU)      # wrong event
    router.emit(Event.JOB_STATUS, "ml", kind=JobKind.ML)           # wrong kind
    router.emit(Event.JOB_STATUS, "cpu", kind=JobKind.CPU)         # match
    assert len(target.read_text().strip().splitlines()) == 1


def test_progress_throttled_by_step(router: Router, tmp_path: Path) -> None:
    target = tmp_path / "chat.jsonl"
    router.add_subscriber(name="chatty", channel=Channel.CHAT, target=str(target),
                          min_progress_pct=10)
    job = router.store.create_job(
        CPUJobSpec(shape="cpu3m-8", image="python:3.12-slim", command="echo"), owner_id="u")
    for pct in (5, 12, 18, 25):
        router.emit(Event.JOB_PROGRESS, f"{pct}%", job_id=job.id, kind=JobKind.CPU,
                    payload={"progress_pct": pct})
    # crossings of 10 and 20 only
    assert len(target.read_text().strip().splitlines()) == 2


def test_webhook_delivery_and_failure_becomes_partial(router: Router) -> None:
    received: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    port = server.server_address[1]
    router.add_subscriber(name="hook", channel=Channel.WEBHOOK,
                          target=f"http://127.0.0.1:{port}/hook")
    router.add_subscriber(name="dead", channel=Channel.WEBHOOK,
                          target="http://127.0.0.1:1/nowhere")
    n = router.emit(Event.JOB_QUEUED, "hi", kind=JobKind.CPU)
    server.shutdown()
    assert len(received) == 1 and received[0]["event"] == "job_queued"
    assert n.status == "partial"
    assert {d["ok"] for d in n.deliveries} == {True, False}


def test_disabled_subscriber_and_settings_persist(router: Router) -> None:
    sub = router.add_subscriber(name="chatty", channel=Channel.LOG)
    router.set_enabled(sub.id, False)
    assert Router(router.store).subscribers()[0].enabled is False  # re-read from store
    router.emit(Event.JOB_QUEUED, "hi", kind=JobKind.CPU)
    assert router.store.list_notifications()[0].status == "sent"


def test_retry_settles_partial_notification(router: Router, tmp_path: Path) -> None:
    target = tmp_path / "chat.jsonl"
    router.add_subscriber(name="chatty", channel=Channel.CHAT, target=str(target))
    # break the target by using a directory as the file path
    router.remove(router.subscribers()[0].id)
    router.add_subscriber(name="broken", channel=Channel.CHAT, target=str(tmp_path))
    n = router.emit(Event.JOB_QUEUED, "hi", kind=JobKind.CPU)
    assert n.status == "partial"
    router.remove(router.subscribers()[0].id)
    router.add_subscriber(name="chatty", channel=Channel.CHAT, target=str(target))
    assert router.retry(n.id).status == "sent"


def test_subscriber_validation() -> None:
    with pytest.raises(ValueError):
        Subscriber(id="x", name="n", channel=Channel.CHAT)  # chat needs a target
    with pytest.raises(ValueError):
        Subscriber(id="x", name="n", channel=Channel.LOG, events=("nope",))


def test_cpu_job_creation_emits_queued_via_app(tmp_path: Path) -> None:
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"))
    job = app.create_cpu_job(shape="cpu3m-8", image="python:3.12-slim", command="echo hi")
    notes = app.store.list_notifications(job_id=job.id)
    assert [n.event for n in notes] == [Event.JOB_QUEUED]

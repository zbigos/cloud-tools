"""The HTTP side: routes, forms, and the thread that ticks the scheduler."""

from __future__ import annotations

import json
import logging
import threading
from http.server import ThreadingHTTPServer
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from .formatting import _esc
from .pages import render_archive, render_dashboard, render_ml_job, render_notifications
from ..money.pools import cost_info
from ..schema import JobKind, LifetimeMode
from ..store import JobError
from .live import change_events
from .render import load, render
from .guard import GuardedHandler, subscriber_fields

if TYPE_CHECKING:
    from ..server import OrchestratorApp as App

log = logging.getLogger(__name__)


def _error_page(message: str) -> bytes:
    return render("error.html", {"message": _esc(message)}).encode()


# ------------------------------------------------------------------ HTTP ---

MAX_FORM = 4 << 20


class _Form(dict[str, str]):
    """Form fields. A missing one is the sender's mistake, not ours."""

    def __missing__(self, field: str) -> str:
        raise ValueError(f"the field {field!r} is missing")


def _number(text: str, name: str, *, low: int, high: int) -> int:
    if not text.strip().isascii() or not text.strip().isdigit() or not low <= int(text[:20]) <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}, got {text[:40]!r}")
    return int(text)


def _choice(value: str, yes: str, no: str) -> bool:
    if value not in (yes, no):
        raise ValueError(f"value must be {yes!r} or {no!r}, got {value!r}")
    return value == yes


def make_handler(app: App) -> type[GuardedHandler]:
    """The request handler class for ``app``: all routes and form actions."""
    class Handler(GuardedHandler):
        server_version = "Orchestrator/0.1"

        def log_message(self, *args: Any) -> None:  # keep the console quiet
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _stream_events(self) -> None:
            """Runs until the browser leaves or the daemon stops. It has this thread to itself."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            assert isinstance(self.server, WebServer)
            try:
                for event in change_events(app.store, self.server.stop_ticking):
                    self.wfile.write(event)
            except ConnectionError:
                pass  # the page was closed

        def do_GET(self) -> None:
            if urlparse(self.path).path == "/api/events":
                self._stream_events()
            elif urlparse(self.path).path == "/live.js":
                self._send(load("live.js").encode(), "text/javascript; charset=utf-8")
            elif urlparse(self.path).path == "/api/state":
                self._send(json.dumps(app.state(), indent=2).encode(), "application/json")
            elif urlparse(self.path).path == "/api/notifications":
                query = parse_qs(urlparse(self.path).query)
                try:
                    limit = _number(query.get("limit", ["50"])[0], "limit", low=1, high=1000)
                except ValueError as exc:
                    self._send(json.dumps({"error": str(exc)}).encode(), "application/json", 400)
                    return
                jobs = app.store.list_notifications(job_id=query.get("job_id", [""])[0] or None, limit=limit)
                self._send(json.dumps([n.to_dict() for n in jobs], indent=2).encode(),
                           "application/json")
            elif urlparse(self.path).path == "/notifications":
                self._send(render_notifications(app).encode(), "text/html; charset=utf-8")
            elif urlparse(self.path).path == "/archive":
                self._send(render_archive(app).encode(), "text/html; charset=utf-8")
            elif urlparse(self.path).path.startswith("/job/"):
                try:
                    body = render_ml_job(app, urlparse(self.path).path.removeprefix("/job/"))
                except (JobError, ValueError) as exc:
                    self._send(_error_page(str(exc)), "text/html; charset=utf-8", 404)
                else:
                    self._send(body.encode(), "text/html; charset=utf-8")
            elif urlparse(self.path).path.startswith("/api/job/"):
                try:
                    job = app.store.get_job(urlparse(self.path).path.removeprefix("/api/job/"))
                    if job.kind is not JobKind.ML:
                        raise ValueError(f"job {job.id} is a {job.kind.value} job, not an ML job")
                    payload = {"job": job.to_dict(), **cost_info(app.store, job),
                               "context": app.store.get_ml_context(job.id).to_dict(),
                               "children": [j.to_dict() for j in app.store.list_jobs()
                                            if j.parent_job_id == job.id]}
                except (JobError, ValueError) as exc:
                    self._send(json.dumps({"error": str(exc)}).encode(), "application/json", 404)
                else:
                    self._send(json.dumps(payload, indent=2).encode(), "application/json")
            elif urlparse(self.path).path == "/":
                self._send(render_dashboard(app).encode(), "text/html; charset=utf-8")
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            action = urlparse(self.path).path.removeprefix("/action/")
            try:
                length = _number(self.headers.get("Content-Length") or "0", "Content-Length", low=0, high=MAX_FORM)
                parsed = parse_qs(self.rfile.read(length).decode())
                self._dispatch(action, _Form((k, v[0]) for k, v in parsed.items()), parsed)
            except (ValueError, JobError) as exc:
                self._send(_error_page(str(exc)), "text/html; charset=utf-8", 400)
                return
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()

        def _dispatch(self, action: str, form: dict[str, str],
                      multi: dict[str, list[str]]) -> None:
            if action == "scheduler":
                app.set_scheduler_running(_choice(form["value"], "start", "stop"))
            elif action == "archive-threshold":
                app.set_archive_threshold_h(float(form["hours"]))
            elif action == "auto_pod_creation":
                app.set_auto_pod_creation(_choice(form["value"], "on", "off"))
            elif action == "kickoff-pod":
                app.kick_off_pod(
                    model=form["model"], shape=form["shape"],
                    lifetime=LifetimeMode(form["lifetime"]),
                    lifetime_bound_s=int(form["lifetime_bound_s"]) if form.get("lifetime_bound_s") else None,
                    max_jobs=int(form.get("max_jobs") or 4))
            elif action == "terminate-pod":
                app.terminate_pod(form["pod_key"])
            elif action == "cancel-job":
                app.cancel_job(form["job_id"])
            elif action == "add-subscriber":
                app.router.add_subscriber(
                    **subscriber_fields(form, multi, app.store.path.parent / "chat"))
            elif action == "toggle-subscriber":
                app.router.set_enabled(form["sub_id"], _choice(form["value"], "on", "off"))
            elif action == "delete-subscriber":
                app.router.remove(form["sub_id"])
            elif action == "retry-notification":
                try:
                    app.router.retry(form["notification_id"])
                except KeyError as exc:
                    raise ValueError(str(exc.args[0])) from None
            elif action == "new-ml-job":
                app.create_ml_job(
                    prompt=form["prompt"], model=form["model"],
                    system_prompt=form.get("system_prompt") or None,
                    max_turns=int(form["max_turns"]) if form.get("max_turns") else None)
            elif action == "new-cpu-job":
                app.create_cpu_job(shape=form["shape"], image=form["image"], command=form["command"])
            else:
                raise ValueError(f"unknown action {action!r}")

    return Handler


class WebServer(ThreadingHTTPServer):
    """The web UI, plus the thread that ticks the scheduler next to it."""

    def __init__(self, app: App, host: str, port: int) -> None:
        super().__init__((host, port), make_handler(app))
        self.bind_host = host  # checked by GuardedHandler
        self.stop_ticking = threading.Event()
        self._app = app
        self.scheduler_thread = threading.Thread(target=self._tick_until_stopped, daemon=True)

    def _tick_until_stopped(self) -> None:
        while True:  # the first tick comes at once: after a restart there may be jobs to pick up
            try:
                self._app.tick()
            except Exception:  # e.g. the database is locked; this thread must never die
                log.exception("tick failed; trying again")
            if self.stop_ticking.wait(self._app.tick_seconds):
                return


def make_server(app: App, host: str = "127.0.0.1", port: int = 8080) -> WebServer:
    """Bind the port and start the scheduler thread. The caller runs ``serve_forever()``."""
    server = WebServer(app, host, port)
    server.scheduler_thread.start()
    return server

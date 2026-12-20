"""The orchestrator daemon: a scheduler tick plus a plain-HTML control UI.

Stdlib only (``http.server``). The daemon *sits and chills*: it reads the
:class:`JobStore`, and on each tick (when the scheduler is started) assigns
queued ML jobs to pods, provisions pods through a :class:`PodBackend`, and
retires pods whose lifetime has run out. The default backend is dry-run —
it hands out synthetic instance ids and creates nothing real; a RunPod
backend arrives with the runner. The web UI is server-rendered HTML with
plain POST forms: no JavaScript, no framework.

Control surface, all via forms on ``/``:

- start/stop the scheduler (persisted in the ``meta`` table),
- allow/disallow *automatic* pod creation for queued ML jobs,
- kick off a pod by hand (model, shape, lifetime, capacity) and assign
  every pending job for that model to it,
- terminate a pod, cancel a job, queue a new ML or CPU job.

``GET /api/state`` returns the same view as JSON.
"""

from __future__ import annotations

import html
import json
import threading
import time
from typing import Callable
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

from .catalog import MODELS, shape_rate_per_hr
from .cpu import CPUJobSpec
from .discover import ExternalPod, discover_pods
from .ml import MLJobSpec
from .pods import Pod, PodSpec, PodStatus
from .schema import Job, JobKind, JobStatus, LifetimeMode
from .store import JobError, JobStore

SCHEDULER_KEY = "scheduler_running"
AUTO_POD_KEY = "auto_pod_creation"
ACTIVE_STATUSES = (JobStatus.PROVISIONING, JobStatus.SETUP, JobStatus.RUNNING,
                   JobStatus.COLLECTING, JobStatus.DESTROYING)


# ---------------------------------------------------------------- backend --

class PodBackend(Protocol):
    def provision(self, pod: Pod) -> str:
        """Create the pod's instance and return its instance id."""
        ...

    def destroy(self, pod: Pod) -> None:
        ...


class DryRunBackend:
    """Creates nothing. Pods get synthetic ids so the state machine runs."""

    def provision(self, pod: Pod) -> str:
        return f"dryrun-{pod.pod_key}"

    def destroy(self, pod: Pod) -> None:
        pass


# ------------------------------------------------------------------- app ---

class OrchestratorApp:
    def __init__(self, store: JobStore, *, backend: PodBackend | None = None,
                 owner_id: str = "operator", tick_seconds: float = 5.0,
                 discover: Callable[[], list[ExternalPod]] | None = None,
                 discovery_ttl: float = 30.0) -> None:
        self.store = store
        self.backend: PodBackend = backend if backend is not None else DryRunBackend()
        self.owner_id = owner_id
        self.tick_seconds = tick_seconds
        self._discover = discover if discover is not None else discover_pods
        self._discovery_ttl = discovery_ttl
        self._external_cache: tuple[float, list[ExternalPod]] = (0.0, [])
        self._lock = threading.Lock()

    # -- control flags (persisted in meta) -----------------------------------
    def scheduler_running(self) -> bool:
        return self.store.get_setting(SCHEDULER_KEY, "0") == "1"

    def set_scheduler_running(self, running: bool) -> None:
        self.store.set_setting(SCHEDULER_KEY, "1" if running else "0")

    def auto_pod_creation(self) -> bool:
        return self.store.get_setting(AUTO_POD_KEY, "0") == "1"

    def set_auto_pod_creation(self, enabled: bool) -> None:
        self.store.set_setting(AUTO_POD_KEY, "1" if enabled else "0")

    # -- tick ------------------------------------------------------------------
    def tick(self) -> None:
        """One scheduler pass. No-op while the scheduler is stopped."""
        with self._lock:
            if not self.scheduler_running():
                return
            self._provision_pods()
            self._assign_queued_ml_jobs()
            self._provision_pods()  # catch pods created by assignment in the same tick
            self._assign_queued_ml_jobs()  # and advance their jobs to running
            self._retire_pods()

    def _assign_queued_ml_jobs(self) -> None:
        # Queued jobs may need a pod; provisioning jobs just need their pod to be up.
        jobs = (self.store.list_jobs(kind=JobKind.ML, status=JobStatus.QUEUED)
                + self.store.list_jobs(kind=JobKind.ML, status=JobStatus.PROVISIONING))
        for job in jobs:
            pod = self.store.get_pod(job.pod_key) if job.pod_key else None
            if pod is None:
                if not self.auto_pod_creation():
                    continue
                pod = self.store.find_pod_for(job.spec.model)  # type: ignore[attr-defined]
                if pod is None and job.spec.model in MODELS:  # type: ignore[attr-defined]
                    info = MODELS[job.spec.model]  # type: ignore[attr-defined]
                    pod = self.store.create_pod(
                        PodSpec(model=info.model, shape=info.shape, max_jobs=info.max_jobs),
                        owner_id=self.owner_id)
                if pod is not None:
                    self.store.assign_pod(job.id, pod.pod_key)
            # Assigned jobs advance queued -> provisioning -> running once the pod is up.
            if pod is not None:
                self.store.update_status(job.id, JobStatus.PROVISIONING)
                if pod.status is PodStatus.RUNNING:
                    self.store.update_status(job.id, JobStatus.RUNNING)

    def _provision_pods(self) -> None:
        for pod in self.store.list_pods(status=PodStatus.PROVISIONING):
            instance_id = self.backend.provision(pod)
            self.store.attach_pod_instance(pod.pod_key, instance_id, provider="dryrun")
            self.store.update_pod_status(pod.pod_key, PodStatus.RUNNING)

    def _retire_pods(self) -> None:
        now = datetime.now(timezone.utc)
        for pod in self.store.list_pods(status=PodStatus.RUNNING):
            age_s = (now - pod.created_at).total_seconds()
            if pod.lifetime is LifetimeMode.TERMINATE_TIME_BOUND and pod.lifetime_bound_s \
                    and age_s >= pod.lifetime_bound_s:
                self.terminate_pod(pod.pod_key)
            elif pod.lifetime is LifetimeMode.TERMINATE_WHEN_DONE:
                jobs = self.store.jobs_by_pod(pod.pod_key)
                if jobs and all(j.is_terminal for j in jobs):
                    self.terminate_pod(pod.pod_key)

    # -- operator actions --------------------------------------------------------
    def terminate_pod(self, pod_key: str) -> Pod:
        pod = self.store.get_pod(pod_key)
        if pod.status is PodStatus.TERMINATED:
            return pod
        try:
            self.backend.destroy(pod)
        except Exception:
            pass  # state must move even if the backend is grumpy
        if pod.status is PodStatus.RUNNING:
            self.store.update_pod_status(pod_key, PodStatus.TERMINATING)
        self.store.update_pod_status(pod_key, PodStatus.TERMINATED)
        for job in self.store.jobs_by_pod(pod_key):
            if not job.is_terminal:
                if job.status is JobStatus.QUEUED:
                    self.store.update_status(job.id, JobStatus.CANCELLED, error="pod terminated")
                else:
                    self.store.update_status(job.id, JobStatus.FAILED, error="pod terminated")
        return self.store.get_pod(pod_key)

    def kick_off_pod(self, *, model: str, shape: str, lifetime: LifetimeMode = LifetimeMode.TERMINATE_WHEN_DONE,
                     lifetime_bound_s: int | None = None, max_jobs: int = 4) -> Pod:
        """Create a pod by hand and assign pending jobs for ``model`` to it."""
        pod = self.store.create_pod(
            PodSpec(model=model, shape=shape, lifetime=lifetime,
                    lifetime_bound_s=lifetime_bound_s, max_jobs=max_jobs),
            owner_id=self.owner_id)
        assigned = 0
        for job in self.store.list_jobs(kind=JobKind.ML, status=JobStatus.QUEUED):
            if assigned >= max_jobs:
                break
            if job.spec.model == model and job.pod_key is None:  # type: ignore[attr-defined]
                self.store.assign_pod(job.id, pod.pod_key)
                assigned += 1
        return pod

    def create_ml_job(self, *, prompt: str, model: str, system_prompt: str | None = None,
                      max_turns: int | None = None) -> Job:
        return self.store.create_job(
            MLJobSpec(prompt=prompt, model=model, system_prompt=system_prompt or None,
                      max_turns=max_turns),
            owner_id=self.owner_id)

    def create_cpu_job(self, *, shape: str, image: str, command: str) -> Job:
        return self.store.create_job(
            CPUJobSpec(shape=shape, image=image, command=command), owner_id=self.owner_id)

    def external_pods(self) -> list[ExternalPod]:
        """Pods already running via podctl, cached for ``discovery_ttl``."""
        now = time.monotonic()
        if now - self._external_cache[0] >= self._discovery_ttl:
            try:
                self._external_cache = (now, self._discover())
            except Exception:
                self._external_cache = (now, [])
        return self._external_cache[1]

    # -- view --------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        pods = []
        for pod in self.store.list_pods():
            rate = shape_rate_per_hr(pod.shape)
            pods.append({**pod.to_dict(), "jobs_live": len(
                [j for j in self.store.jobs_by_pod(pod.pod_key) if not j.is_terminal]),
                "jobs_total": len(self.store.jobs_by_pod(pod.pod_key)),
                "rate_per_hr": rate, "cost": _pod_cost(pod, rate, now)})
        jobs = [j.to_dict() for j in self.store.list_jobs()]
        return {
            "scheduler_running": self.scheduler_running(),
            "auto_pod_creation": self.auto_pod_creation(),
            "dry_run": isinstance(self.backend, DryRunBackend),
            "pods": pods,
            # Orchestrator-managed pods also appear in podctl's list once
            # provisioned: show them once, as managed. Only the rest are
            # external (unmanaged).
            "external_pods": [p.to_dict() for p in self.external_pods()
                              if p.instance_id not in {q["instance_id"] for q in pods if q.get("instance_id")}],
            "pending": [j for j in jobs if j["status"] == JobStatus.QUEUED.value],
            "active": [j for j in jobs if j["status"] in {s.value for s in ACTIVE_STATUSES}],
            "finished": [j for j in jobs if j["status"] in {"succeeded", "failed", "cancelled"}][-20:],
            "burn_per_hr": sum(p["rate_per_hr"] or 0 for p in pods
                               if p["status"] in ("provisioning", "running")),
        }


def _pod_cost(pod: Pod, rate: float | None, now: datetime) -> float | None:
    if rate is None:
        return None
    end = pod.terminated_at or now
    return round(rate * max(0.0, (end - pod.created_at).total_seconds()) / 3600, 4)


def _external_cost(created_at: Any, rate: float | None, now: datetime) -> float | None:
    if rate is None or not created_at:
        return None
    try:
        start = datetime.fromisoformat(created_at)
    except (TypeError, ValueError):
        return None
    return round(rate * max(0.0, (now - start).total_seconds()) / 3600, 4)


# ----------------------------------------------------------------- HTML ----

def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _bar(pct: Any) -> str:
    """Old-school ASCII progress bar: ten cells, no colour."""
    try:
        filled = max(0, min(10, round(float(pct) / 10)))
    except (TypeError, ValueError):
        filled = 0
    return "[" + "█" * filled + "░" * (10 - filled) + "]"


def _fmt_dt(dt: Any) -> str:
    return _esc(dt) if dt else "—"


def _age(dt: Any) -> str:
    if not dt:
        return "—"
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt)
        except ValueError:
            return _esc(dt)
    try:
        seconds = (datetime.now(timezone.utc) - dt).total_seconds()
    except TypeError:
        return _esc(dt)
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m"


def _job_row(job: dict, *, with_cancel: bool) -> str:
    spec = job.get("spec", {})
    detail = _esc(spec.get("model") or spec.get("shape") or "")
    target = _esc(job.get("pod_key") or job.get("instance_id") or "—")
    cancel = (f'<form method="post" action="/action/cancel-job" style="display:inline">'
              f'<input type="hidden" name="job_id" value="{_esc(job["id"])}">'
              f'<button type="submit">Cancel</button></form>') if with_cancel else ""
    return (f"<tr><td>{_esc(job.get('name'))}</td><td>{_esc(job['kind'])}</td>"
            f"<td>{detail}</td><td>{_esc(job['status'])}</td><td>{target}</td>"
            f"<td>{_bar(job.get('progress_pct', 0))} {_esc(job.get('progress_pct', 0))}%</td>"
            f"<td>{_age(job.get('created_at'))}</td>"
            f"<td>{cancel}</td></tr>")


def render_dashboard(app: OrchestratorApp) -> str:
    state = app.state()
    # One table: orchestrator-managed pods first, then external ones
    # (deduped by instance id in state()), marked (unmanaged).
    now = datetime.now(timezone.utc)
    rows = []
    for p in state["pods"]:
        term = p["status"] == "terminated"
        action = ("" if term else
                  f'<form method="post" action="/action/terminate-pod" style="display:inline">'
                  f'<input type="hidden" name="pod_key" value="{_esc(p["pod_key"])}">'
                  f'<button type="submit">Terminate</button></form>')
        rows.append(
            f"<tr><td><code>{_esc(p['pod_key'])}</code></td><td>{_esc(p['model'])}</td>"
            f"<td>{_esc(p['shape'])}</td><td>{_esc(p['status'])}</td>"
            f"<td>{_esc(p['lifetime'])}</td><td>{p['jobs_live']}/{p['jobs_total']}</td>"
            f"<td>{_esc(p.get('instance_id') or '—')}</td><td>{_age(p.get('created_at'))}</td>"
            f"<td>{'${:g}/hr'.format(p['rate_per_hr']) if p['rate_per_hr'] else 'unknown'}</td>"
            f"<td>{'$'+format(p['cost'], '.4f') if p['cost'] is not None else '—'}</td>"
            f"<td>{action}</td></tr>")
    for p in state["external_pods"]:
        cost = _external_cost(p.get("created_at"), p.get("cost_per_hr"), now)
        rows.append(
            f"<tr><td><code>{_esc(p['instance_id'])}</code> (unmanaged)</td>"
            f"<td>{_esc(p.get('model') or '—')}</td><td>{_esc(p['shape'])}</td>"
            f"<td>{_esc(p['status'])}</td><td>—</td><td>—</td>"
            f"<td>{_esc(p['instance_id'])}</td><td>{_age(p.get('created_at'))}</td>"
            f"<td>{'${:g}/hr'.format(p['cost_per_hr']) if p['cost_per_hr'] is not None else 'unknown'}</td>"
            f"<td>{'$'+format(cost, '.4f') if cost is not None else '—'}</td>"
            f"<td><i>not managed by orchestrator</i></td></tr>")
    pending = "".join(_job_row(j, with_cancel=True) for j in state["pending"]) or \
        '<tr><td colspan="8"><i>Nothing pending.</i></td></tr>'
    active = "".join(_job_row(j, with_cancel=True) for j in state["active"]) or \
        '<tr><td colspan="8"><i>Nothing active.</i></td></tr>'
    finished = "".join(
        f"<tr><td>{_esc(j.get('name'))}</td><td>{_esc(j['kind'])}</td>"
        f"<td>{_esc(j['status'])}</td><td>{_fmt_dt(j.get('finished_at'))}</td>"
        f"<td>{_esc(j.get('error') or '')}</td></tr>"
        for j in state["finished"]) or '<tr><td colspan="5"><i>Nothing finished yet.</i></td></tr>'

    model_opts = "".join(f'<option value="{m}">{_esc(m)}</option>' for m in MODELS)
    seen_shapes: list[str] = []
    for info in MODELS.values():
        if info.shape not in seen_shapes:
            seen_shapes.append(info.shape)
    shape_opts = "".join(f'<option value="{_esc(s)}">{_esc(s)}</option>' for s in seen_shapes)
    sched = state["scheduler_running"]
    auto = state["auto_pod_creation"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Orchestrator</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body {{ background:#fff; color:#000; font-family: 'Times New Roman', Times, serif; margin:0; }}
 header {{ background:#000; color:#fff; padding:1.2rem 1.5rem; border-bottom:4px solid #fff; outline:4px solid #000; }}
 header h1 {{ margin:0; font-size:1.8rem; letter-spacing:.03em; }}
 header p {{ margin:.3rem 0 0; font-style:italic; }}
 main {{ max-width:1100px; margin:0 auto; padding:1rem 1.5rem 3rem; }}
 h2 {{ border-bottom:2px solid #000; padding-bottom:.2rem; margin-top:2rem; }}
 table {{ border-collapse:collapse; width:100%; background:#fff; }}
 th, td {{ border:1px solid #000; padding:.3rem .45rem; text-align:left; font-size:.8rem; white-space:nowrap; }}
 th {{ background:#fff; }}
 code {{ font-family:'Courier New', Courier, monospace; }}
 a {{ color:#000; }}
 .controls {{ display:flex; gap:2rem; flex-wrap:wrap; background:#fff; border:2px solid #000; padding:1rem; }}
 .controls form {{ margin:0; }}
 button {{ font:inherit; padding:.3rem .9rem; cursor:pointer; background:#fff; color:#000; border:2px solid #000; }}
 .note {{ font-style:italic; }}
 label {{ display:block; margin:.4rem 0; }}
 input, select, textarea {{ font:inherit; padding:.3rem; background:#fff; color:#000; border:1px solid #000; }}
</style></head>
<body>
<header><h1>Orchestrator</h1>
<p>Scheduler: <b>{'RUNNING' if sched else 'STOPPED'}</b> ·
Automatic pod creation: <b>{'ALLOWED' if auto else 'DISALLOWED'}</b> ·
Current burn: <b>${state['burn_per_hr']:g}/hr</b></p></header>
<main>
<section class="controls">
  <form method="post" action="/action/scheduler">
    <b>Scheduler</b><br>
    <button type="submit" name="value" value="start" {'disabled' if sched else ''}>Start scheduler</button>
    <button type="submit" name="value" value="stop" {'disabled' if not sched else ''}>Stop scheduler</button>
  </form>
  <form method="post" action="/action/auto_pod_creation">
    <b>Automatic pod creation</b><br>
    <button type="submit" name="value" value="on" {'disabled' if auto else ''}>Allow</button>
    <button type="submit" name="value" value="off" {'disabled' if not auto else ''}>Disallow</button>
    <span class="note">When allowed, queued ML jobs get pods automatically (reusing a pod
    with a free slot first). When disallowed, use “Kick off a pod” below.</span>
  </form>
</section>
{f'<p class="note">Dry-run backend: pods receive synthetic instance ids; no real instances are created.</p>' if state['dry_run'] else ''}

<h2>Pods</h2>
<p class="note">Orchestrator-managed pods first; pods discovered via podctl that the
orchestrator does not manage are marked (unmanaged). Rates for unmanaged pods are
provider-reported; the rest are catalogue estimates.</p>
<table><tr><th>Pod</th><th>Model</th><th>Shape</th><th>Status</th><th>Lifetime</th>
<th>Jobs live/total</th><th>Instance</th><th>Age</th><th>Rate</th><th>Cost</th><th></th></tr>
{''.join(rows) or '<tr><td colspan="11"><i>No pods.</i></td></tr>'}</table>

<h2>Pending (queued)</h2>
<table><tr><th>Name</th><th>Kind</th><th>Model / Shape</th><th>Status</th>
<th>Pod / Instance</th><th>Progress</th><th>Age</th><th></th></tr>{pending}</table>

<h2>Kick off a pod</h2>
<p class="note">Create a pod by hand and assign every pending ML job for that model to it
(up to its capacity). This is the manual counterpart to automatic pod creation.</p>
<form method="post" action="/action/kickoff-pod">
<label>Model <select name="model">{model_opts}</select></label>
<label>Shape <select name="shape">{shape_opts}</select></label>
<label>Lifetime <select name="lifetime">
<option value="terminate_when_done">terminate_when_done (destroy when last job finishes)</option>
<option value="terminate_time_bound">terminate_time_bound (destroy after bound)</option>
<option value="no_terminate">no_terminate (never auto-destroy)</option></select></label>
<label>Bound, seconds (time-bound only) <input type="number" name="lifetime_bound_s" min="1"></label>
<label>Max jobs <input type="number" name="max_jobs" value="4" min="1"></label>
<button type="submit">Kick off pod</button>
</form>

<h2>Active</h2>
<table><tr><th>Name</th><th>Kind</th><th>Model / Shape</th><th>Status</th>
<th>Pod / Instance</th><th>Progress</th><th>Age</th><th></th></tr>{active}</table>

<h2>Recently finished</h2>
<table><tr><th>Name</th><th>Kind</th><th>Status</th><th>Finished</th><th>Error</th></tr>{finished}</table>

<h2>Queue a new ML job</h2>
<form method="post" action="/action/new-ml-job">
<label>Model <select name="model">{model_opts}</select></label>
<label>Prompt <textarea name="prompt" rows="4" cols="70" required></textarea></label>
<label>System prompt <input type="text" name="system_prompt" size="70"></label>
<label>Max turns <input type="number" name="max_turns" min="1"></label>
<button type="submit">Queue ML job</button>
</form>

<h2>Queue a new CPU job</h2>
<form method="post" action="/action/new-cpu-job">
<label>Shape <input type="text" name="shape" required></label>
<label>Image <input type="text" name="image" required></label>
<label>Command <input type="text" name="command" required></label>
<button type="submit">Queue CPU job</button>
</form>
</main></body></html>"""


# ------------------------------------------------------------------ HTTP ---

def _error_page(message: str) -> bytes:
    return f"<!doctype html><title>Error</title><h1>Error</h1><p>{_esc(message)}</p>" \
        '<p><a href="/">Back</a></p>'.encode()


def make_handler(app: OrchestratorApp) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "Orchestrator/0.1"

        def log_message(self, *args: Any) -> None:  # keep the console quiet
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if urlparse(self.path).path == "/api/state":
                self._send(json.dumps(app.state(), indent=2).encode(), "application/json")
            elif urlparse(self.path).path == "/":
                self._send(render_dashboard(app).encode(), "text/html; charset=utf-8")
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            action = urlparse(self.path).path.removeprefix("/action/")
            length = int(self.headers.get("Content-Length") or 0)
            form = {k: v[0] for k, v in parse_qs(self.rfile.read(length).decode()).items()}
            try:
                self._dispatch(action, form)
            except (ValueError, JobError) as exc:
                self._send(_error_page(str(exc)), "text/html; charset=utf-8", 400)
                return
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()

        def _dispatch(self, action: str, form: dict[str, str]) -> None:
            if action == "scheduler":
                app.set_scheduler_running(form["value"] == "start")
            elif action == "auto_pod_creation":
                app.set_auto_pod_creation(form["value"] == "on")
            elif action == "kickoff-pod":
                app.kick_off_pod(
                    model=form["model"], shape=form["shape"],
                    lifetime=LifetimeMode(form["lifetime"]),
                    lifetime_bound_s=int(form["lifetime_bound_s"]) if form.get("lifetime_bound_s") else None,
                    max_jobs=int(form.get("max_jobs") or 4))
            elif action == "terminate-pod":
                app.terminate_pod(form["pod_key"])
            elif action == "cancel-job":
                app.store.update_status(form["job_id"], JobStatus.CANCELLED)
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


def make_server(app: OrchestratorApp, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(app))
    server.app = app  # type: ignore[attr-defined]
    server._stop = threading.Event()  # type: ignore[attr-defined]

    def _scheduler_loop() -> None:
        while not server._stop.wait(app.tick_seconds):  # type: ignore[attr-defined]
            app.tick()

    server._scheduler_thread = threading.Thread(target=_scheduler_loop, daemon=True)  # type: ignore[attr-defined]
    server._scheduler_thread.start()  # type: ignore[attr-defined]
    return server

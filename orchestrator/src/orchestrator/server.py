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
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

from .agent import AgentRuntime
from .catalog import MODELS, shape_rate_per_hr
from .cpu import CPUJobSpec
from .discover import ExternalPod, discover_pods
from .executor import PodctlExecutor, RunHandle
from .notifications import Channel, Event, Router, Subscriber
from .templates import render
from .ml import MLJobSpec
from .pods import Pod, PodSpec, PodStatus
from .schema import Job, JobKind, JobStatus, LifetimeMode
from .store import JobError, JobStore

SCHEDULER_KEY = "scheduler_running"
AUTO_POD_KEY = "auto_pod_creation"
ARCHIVE_THRESHOLD_KEY = "archive_threshold_h"
DEFAULT_ARCHIVE_THRESHOLD_H = 24.0
MAX_IN_FLIGHT_ML_KEY = "max_in_flight_ml"
ACTIVE_STATUSES = (JobStatus.ALLOCATING, JobStatus.PROVISIONING, JobStatus.SETUP,
                   JobStatus.RUNNING, JobStatus.COLLECTING, JobStatus.DESTROYING)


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
                 discovery_ttl: float = 30.0,
                 cpu_executor: PodctlExecutor | None = None,
                 agent_runtime: AgentRuntime | None = None) -> None:
        self.store = store
        self.backend: PodBackend = backend if backend is not None else DryRunBackend()
        self.owner_id = owner_id
        self.tick_seconds = tick_seconds
        self._discover = discover if discover is not None else discover_pods
        self._discovery_ttl = discovery_ttl
        self._external_cache: tuple[float, list[ExternalPod]] = (0.0, [])
        self._lock = threading.Lock()
        self.router = Router(store)
        self.cpu_executor = cpu_executor
        self.agent_runtime = agent_runtime
        self._cpu_workers: set[str] = set()
        self._cpu_runs: dict[str, RunHandle] = {}  # live executor handles, by job id
        self._ml_workers: set[str] = set()          # agent jobs with a live runtime thread

    # -- control flags (persisted in meta) -----------------------------------
    def scheduler_running(self) -> bool:
        return self.store.get_setting(SCHEDULER_KEY, "0") == "1"

    def set_scheduler_running(self, running: bool) -> None:
        self.store.set_setting(SCHEDULER_KEY, "1" if running else "0")

    def auto_pod_creation(self) -> bool:
        return self.store.get_setting(AUTO_POD_KEY, "0") == "1"

    def set_auto_pod_creation(self, enabled: bool) -> None:
        self.store.set_setting(AUTO_POD_KEY, "1" if enabled else "0")

    def archive_threshold_h(self) -> float:
        """Terminal jobs older than this many hours move to the Archive tab."""
        try:
            return float(self.store.get_setting(ARCHIVE_THRESHOLD_KEY, DEFAULT_ARCHIVE_THRESHOLD_H))
        except (TypeError, ValueError):
            return DEFAULT_ARCHIVE_THRESHOLD_H

    def set_archive_threshold_h(self, hours: float) -> None:
        if not (0 < hours <= 24 * 365):
            raise ValueError(f"archive threshold must be 0 < h <= {24 * 365}, got {hours}")
        self.store.set_setting(ARCHIVE_THRESHOLD_KEY, str(hours))

    def max_in_flight_ml(self) -> int:
        """Global cap on concurrently running ML agent jobs.

        The serving GPU overloads with more than one image-heavy job
        at a time, so the scheduler -- not only the cookbook driver's
        --parallel -- enforces a cap. Default 1; raise it (e.g. via
        ``cloudctl settings``) when the instance can take more.
        """
        try:
            value = int(self.store.get_setting(MAX_IN_FLIGHT_ML_KEY, "1"))
        except (TypeError, ValueError):
            return 1
        return max(1, value)

    def set_max_in_flight_ml(self, value: int) -> None:
        if not (1 <= value <= 16):
            raise ValueError(f"max in-flight ML jobs must be 1..16, got {value}")
        self.store.set_setting(MAX_IN_FLIGHT_ML_KEY, str(value))

    # -- notifications -----------------------------------------------------------
    def _transition(self, job_id: str, status: JobStatus, **kw: Any) -> Job:
        """Move a job and tell subscribers. All scheduler transitions go here."""
        job = self.store.update_status(job_id, status, **kw)
        self.router.emit(Event.JOB_STATUS, f"job {job.name or job_id} ({job.kind.value}) -> {status.value}",
                         job_id=job.id, kind=job.kind,
                         payload={"status": status.value, "progress_pct": job.progress_pct,
                                  "pod_key": job.pod_key, "instance_id": job.instance_id})
        return job

    def notify_progress(self, job_id: str, progress_pct: float) -> Job:
        job = self.store.set_progress(job_id, progress_pct)
        self.router.emit(Event.JOB_PROGRESS,
                         f"job {job.name or job_id} ({job.kind.value}) at {progress_pct:g}%",
                         job_id=job.id, kind=job.kind, payload={"progress_pct": progress_pct})
        return job

    def _emit_job_queued(self, job: Job) -> Job:
        self.router.emit(Event.JOB_QUEUED, f"job {job.name or job.id} ({job.kind.value}) queued",
                         job_id=job.id, kind=job.kind,
                         payload={"name": job.name, "pod_key": job.pod_key})
        return job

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
            self._start_cpu_jobs()
            self._start_ml_jobs()

    def _assign_queued_ml_jobs(self) -> None:
        # Queued jobs may need a pod; provisioning jobs just need their pod to be up.
        jobs = (self.store.list_jobs(kind=JobKind.ML, status=JobStatus.QUEUED)
                + self.store.list_jobs(kind=JobKind.ML, status=JobStatus.PROVISIONING))
        for job in jobs:
            pod = self.store.get_pod(job.pod_key) if job.pod_key else None
            if pod is None:
                if not self.auto_pod_creation():
                    continue
                # Reuse beats provisioning: attach to a managed pod with a
                # free slot, else adopt an already-running external one.
                # Instances exist independently of the orchestrator, so if
                # nothing serves this model the job simply waits queued --
                # we never invent a pod record for an instance that does
                # not exist. ML jobs have no spend of their own; spend is a
                # property of the instance.
                pod = self.store.find_pod_for(job.spec.model)  # type: ignore[attr-defined]
                if pod is None:
                    pod = self._adopt_external_pod(job)
                if pod is not None:
                    self.store.assign_pod(job.id, pod.pod_key)
            # Assigned jobs advance queued -> provisioning -> running once the pod is up.
            if pod is not None:
                self._transition(job.id, JobStatus.PROVISIONING)
                if pod.status is PodStatus.RUNNING:
                    self._transition(job.id, JobStatus.RUNNING)

    def _adopt_external_pod(self, job: Job) -> Pod | None:
        """Reuse an already-running external pod serving ``job.spec.model``.

        If podctl already has a live instance serving this preset (e.g. the
        pod this session runs on), adopt it as a ``NO_TERMINATE`` pod record
        instead of inventing a new pod. The instance is real and already
        paid for; creating a second pod record for it would be a lie. The
        agent runtime reaches the model through its chat endpoint, not
        through this record -- this is bookkeeping, made truthful.
        """
        if job.spec.model not in MODELS:
            return None
        info = MODELS[job.spec.model]
        adopted = {p.instance_id for p in self.store.list_pods() if p.instance_id}
        for ext in self.external_pods():
            if ext.status != "running" or ext.model != job.spec.model \
                    or ext.instance_id in adopted:
                continue
            pod = self.store.create_pod(
                PodSpec(model=info.model, shape=ext.shape or info.shape,
                        lifetime=LifetimeMode.NO_TERMINATE, max_jobs=info.max_jobs),
                owner_id=self.owner_id)
            self.store.attach_pod_instance(pod.pod_key, ext.instance_id,
                                           provider=ext.provider or "runpod")
            self.store.update_pod_status(pod.pod_key, PodStatus.RUNNING)
            self.router.emit(Event.POD_PROVISIONED,
                             f"pod {pod.pod_key} adopted existing instance {ext.instance_id} ({ext.model})",
                             payload={"pod_key": pod.pod_key, "instance_id": ext.instance_id,
                                      "adopted": True})
            return pod
        return None

    def _provision_pods(self) -> None:
        for pod in self.store.list_pods(status=PodStatus.PROVISIONING):
            instance_id = self.backend.provision(pod)
            self.store.attach_pod_instance(pod.pod_key, instance_id, provider="dryrun")
            self.store.update_pod_status(pod.pod_key, PodStatus.RUNNING)
            self.router.emit(Event.POD_PROVISIONED,
                             f"pod {pod.pod_key} ({pod.model}) provisioned on {instance_id}",
                             payload={"pod_key": pod.pod_key, "instance_id": instance_id})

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

    def _start_cpu_jobs(self) -> None:
        """Launch a worker thread per queued CPU job (only if an executor is set).

        Gated on ``auto_pod_creation`` just like ML pod provisioning: CPU
        jobs each need their own fresh instance, so disallowing automatic
        creation leaves them queued for a manual kick-off.
        """
        if self.cpu_executor is None or not self.auto_pod_creation():
            return
        for job in self.store.list_jobs(kind=JobKind.CPU, status=JobStatus.QUEUED):
            if job.id in self._cpu_workers:
                continue
            self._cpu_workers.add(job.id)
            threading.Thread(target=self._run_cpu_job, args=(job.id,), daemon=True).start()

    def _start_ml_jobs(self) -> None:
        """Launch an agent-runtime worker per RUNNING ML job (if configured).

        No-op without an ``agent_runtime``: ML jobs still advance
        queued -> provisioning -> running, they just have no agent driving
        them yet. The runtime works in a sealed local sandbox, so starting
        it needs no instance; gating is only the scheduler flag (checked in
        :meth:`tick`). CPU jobs the agent spawns are gated separately by
        ``auto_pod_creation`` in :meth:`_start_cpu_jobs`.
        """
        if self.agent_runtime is None:
            return
        # Global in-flight cap: the serving GPU overloads with several
        # image-heavy jobs at once, and jobs queued via the UI must
        # obey the same limit as driver-scheduled ones. Excess RUNNING
        # jobs simply wait for a free slot on a later tick.
        in_flight = len(self._ml_workers)
        cap = self.max_in_flight_ml()
        for job in self.store.list_jobs(kind=JobKind.ML, status=JobStatus.RUNNING):
            if job.id in self._ml_workers:
                continue
            if in_flight >= cap:
                break
            self._ml_workers.add(job.id)
            in_flight += 1
            threading.Thread(target=self._run_ml_job, args=(job.id,), daemon=True).start()

    def _run_ml_job(self, job_id: str) -> None:
        try:
            assert self.agent_runtime is not None
            self.agent_runtime.run(job_id)
        except Exception as e:
            # The runtime marks its own failures; this is the last resort
            # for exceptions raised before it could take over.
            try:
                job = self.store.get_job(job_id)
                if not job.is_terminal:
                    self._transition(job_id, JobStatus.FAILED,
                                     error=f"agent runtime crashed: {e}")
            except Exception:
                pass
        finally:
            self._ml_workers.discard(job_id)

    def _run_cpu_job(self, job_id: str) -> None:
        try:
            job = self.store.get_job(job_id)
            phase_map = {
                "allocating": JobStatus.ALLOCATING, "provisioning": JobStatus.PROVISIONING,
                "running": JobStatus.RUNNING,
                "collecting": JobStatus.COLLECTING, "destroying": JobStatus.DESTROYING,
            }

            def _on_phase(phase: str) -> None:
                # A cancel may land while the executor is still streaming;
                # terminal jobs must not move again. podctl run can fail
                # after creating the instance but before exec'ing the
                # command (upload/SSH), so the stream may jump
                # provisioning -> destroying: walk the canonical lifecycle
                # instead of failing on an illegal jump.
                job = self.store.get_job(job_id)
                if job.is_terminal:
                    return
                order = [JobStatus.ALLOCATING, JobStatus.PROVISIONING,
                         JobStatus.RUNNING, JobStatus.COLLECTING,
                         JobStatus.DESTROYING]
                target = phase_map[phase]
                if target not in order:
                    return
                current = job.status
                if current is JobStatus.QUEUED:
                    self._transition(job_id, JobStatus.ALLOCATING)
                    current = JobStatus.ALLOCATING
                if current in order and order.index(current) < order.index(target):
                    for step in order[order.index(current) + 1: order.index(target) + 1]:
                        self._transition(job_id, step)

            def _on_instance(instance_id: str) -> None:
                if not self.store.get_job(job_id).is_terminal:
                    self.store.attach_instance(job_id, instance_id, provider="runpod")

            try:
                rc = self.cpu_executor.execute(
                    job.spec,
                    on_phase=_on_phase,
                    on_instance=_on_instance,
                    on_progress=lambda pct: self.notify_progress(job_id, pct),
                    on_started=lambda handle: self._cpu_runs.__setitem__(job_id, handle))
            except Exception as exc:
                current = self.store.get_job(job_id)
                if current.is_terminal:  # cancelled mid-flight: leave it alone
                    return
                if current.status is JobStatus.QUEUED:
                    self._transition(job_id, JobStatus.ALLOCATING)
                self._transition(job_id, JobStatus.FAILED, error=str(exc))
                return
            current = self.store.get_job(job_id)
            if current.is_terminal:  # cancelled mid-flight: the abort already settled it
                return
            if rc == 0:
                self._transition(job_id, JobStatus.SUCCEEDED)
            else:
                self._transition(job_id, JobStatus.FAILED, error=f"podctl run exited {rc}",
                                 exit_code=rc)
        finally:
            self._cpu_workers.discard(job_id)
            self._cpu_runs.pop(job_id, None)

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
        self.router.emit(Event.POD_TERMINATED, f"pod {pod_key} ({pod.model}) terminated",
                         payload={"pod_key": pod_key, "instance_id": pod.instance_id})
        for job in self.store.jobs_by_pod(pod_key):
            if not job.is_terminal:
                if job.status is JobStatus.QUEUED:
                    self._transition(job.id, JobStatus.CANCELLED, error="pod terminated")
                else:
                    self._transition(job.id, JobStatus.FAILED, error="pod terminated")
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
        self.router.emit(Event.POD_CREATED,
                         f"pod {pod.pod_key} ({model}, {shape}) created, {assigned} pending job(s) assigned",
                         payload={"pod_key": pod.pod_key, "model": model, "shape": shape,
                                  "assigned": assigned})
        return pod

    def create_ml_job(self, *, prompt: str, model: str, system_prompt: str | None = None,
                      max_turns: int | None = None) -> Job:
        return self._emit_job_queued(self.store.create_job(
            MLJobSpec(prompt=prompt, model=model, system_prompt=system_prompt or None,
                      max_turns=max_turns),
            owner_id=self.owner_id))

    def create_cpu_job(self, *, shape: str, image: str, command: str) -> Job:
        return self._emit_job_queued(self.store.create_job(
            CPUJobSpec(shape=shape, image=image, command=command), owner_id=self.owner_id))

    def cancel_job(self, job_id: str) -> Job:
        """Cancel a job, aborting its live CPU run if it has one.

        The status flip goes first so the worker thread's own transitions
        see a terminal job and stand down; then the executor handle
        destroys the pod and stops the local ``podctl run`` — a cancelled
        job must not keep billing.
        """
        handle = self._cpu_runs.get(job_id)
        job = self.store.get_job(job_id)
        if not job.is_terminal:
            job = self._transition(job_id, JobStatus.CANCELLED)
        if handle is not None:
            handle.abort()
        return job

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
        externals = self.external_pods()
        by_instance = {p.instance_id: p for p in externals}
        pods = []
        for pod in self.store.list_pods():
            # Terminated pods are history, not current state: the dashboard
            # and API show only live pods (the rows stay in the DB).
            if pod.status is PodStatus.TERMINATED:
                continue
            # A pod bound to a live instance is priced from podctl's
            # provider-reported rate and the instance's real start time,
            # not from the catalogue estimate or the adoption time.
            ext = by_instance.get(pod.instance_id or "")
            rate = (ext.cost_per_hr if ext and ext.cost_per_hr is not None
                    else shape_rate_per_hr(pod.shape))
            pods.append({**pod.to_dict(), "jobs_live": len(
                [j for j in self.store.jobs_by_pod(pod.pod_key) if not j.is_terminal]),
                "jobs_total": len(self.store.jobs_by_pod(pod.pod_key)),
                "rate_per_hr": rate,
                "cost": _pod_cost(pod, rate, now,
                                  started_at=ext.created_at if ext else None)})
        jobs = [j.to_dict() for j in self.store.list_jobs()]
        # ML jobs with a peek into what the agent is doing: turn count and
        # the latest status report it filed (see agent.py).
        agents = []
        for j in jobs:
            if j["kind"] != JobKind.ML.value:
                continue
            ctx = self.store.get_ml_context(j["id"])
            reports = ctx.state.get("status_reports") or []
            # Real prompt size from the server's usage block when the
            # runtime recorded one; estimate only for jobs without one
            # (scripted backends, pre-usage runs).
            agents.append({**j, "turns": len(ctx.messages),
                           "context_tokens": ctx.state.get("context_tokens")
                           or _estimate_context_tokens(ctx),
                           "context_estimated": "context_tokens" not in ctx.state,
                           "last_report": reports[-1]["message"] if reports else "—"})
        # Archive split: manually archived jobs (cloudctl archive), and
        # terminal jobs finished longer than the threshold ago, leave the
        # dashboard's Agents / Recently finished tables and live on the
        # /archive page instead. Non-terminal jobs never archive by age.
        cutoff = now - timedelta(hours=self.archive_threshold_h())

        def _archived(j: dict) -> bool:
            if j.get("archived"):
                return True
            if j["status"] not in {"succeeded", "failed", "cancelled"}:
                return False
            try:
                return datetime.fromisoformat(j["updated_at"]) < cutoff
            except (KeyError, TypeError, ValueError):
                return False

        finished = [j for j in jobs if j["status"] in {"succeeded", "failed", "cancelled"}]
        return {
            "scheduler_running": self.scheduler_running(),
            "auto_pod_creation": self.auto_pod_creation(),
            "archive_threshold_h": self.archive_threshold_h(),
            "dry_run": isinstance(self.backend, DryRunBackend),
            "pods": pods,
            # Orchestrator-managed pods also appear in podctl's list once
            # provisioned: show them once, as managed. Only the rest are
            # external (unmanaged).
            # Managed pods (ML) and CPU jobs both appear in podctl's list once
            # provisioned: show them once, as managed. Only the rest are external.
            "external_pods": [p.to_dict() for p in externals
                              if p.instance_id not in {q["instance_id"] for q in pods if q.get("instance_id")}
                              and p.instance_id not in {j.get("instance_id") for j in jobs if j.get("instance_id")}],
            "pending": [j for j in jobs if j["status"] == JobStatus.QUEUED.value
                        and not _archived(j)],
            "active": [j for j in jobs if j["status"] in {s.value for s in ACTIVE_STATUSES}
                       and not _archived(j)],
            "finished": [j for j in finished if not _archived(j)][-20:],
            "archived": [j for j in finished if _archived(j)][-100:],
            "agents": [j for j in agents if not _archived(j)][-20:],
            "archived_agents": [j for j in agents if _archived(j)][-100:],
            "burn_per_hr": sum(p["rate_per_hr"] or 0 for p in pods
                               if p["status"] in ("provisioning", "running")),
            "notifications": [n.to_dict() for n in self.store.list_notifications(limit=15)],
            "subscribers": [s.to_dict() for s in self.router.subscribers()],
        }


def _pod_cost(pod: Pod, rate: float | None, now: datetime,
              started_at: datetime | None = None) -> float | None:
    if rate is None:
        return None
    end = pod.terminated_at or now
    start = started_at or pod.created_at
    return round(rate * max(0.0, (end - start).total_seconds()) / 3600, 4)


def _external_cost(created_at: Any, rate: float | None, now: datetime) -> float | None:
    if rate is None or not created_at:
        return None
    try:
        start = datetime.fromisoformat(created_at)
    except (TypeError, ValueError):
        return None
    return round(rate * max(0.0, (now - start).total_seconds()) / 3600, 4)


# ------------------------------------------------------------- rendering ----
# All markup lives in templates/*.html; this section only formats values
# and composes rows. See templates.py for the {{ placeholder }} engine.

def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _bar(pct: Any) -> str:
    """Old-school ASCII progress bar: ten cells, no colour."""
    try:
        filled = max(0, min(10, round(float(pct) / 10)))
    except (TypeError, ValueError):
        filled = 0
    return "[" + "█" * filled + "░" * (10 - filled) + "]"


def _pretty(content: str) -> str:
    """Pretty-print JSON-looking content, decoding \\uXXXX and \\n escapes.

    Stored canonical actions / tool results are JSON strings; rendering
    them raw shows escape sequences instead of the Polish text and
    real newlines. Non-JSON content passes through verbatim.
    """
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError):
        return content
    if isinstance(parsed, (dict, list)):
        return json.dumps(parsed, ensure_ascii=False, indent=2)
    return content


# Fallback estimate only, for jobs whose backend reported no usage:
# vision token allowance per attached image (bands/crops are 3500px
# wide) plus the standard chars/4 text heuristic.
_IMAGE_TOKENS_EST = 1500


def _estimate_context_tokens(ctx: Any) -> int:
    chars = sum(len(m.content) for m in ctx.messages)
    images = sum(len(m.images) for m in ctx.messages)
    return -(-chars // 4) + _IMAGE_TOKENS_EST * images  # ceil(chars / 4)


def _fmt_context(tokens: int, *, estimated: bool = False) -> str:
    mark = "~" if estimated else ""
    if tokens >= 1000:
        return f"{mark}{tokens / 1000:g}k tok"
    return f"{mark}{tokens} tok"


def _fmt_dt(dt: Any) -> str:
    return _esc(dt) if dt else "—"


def _elapsed(dt: Any, since: Any) -> str:
    """Time from ``since`` to ``dt`` (ISO strings or datetimes), e.g. '12m 03s'."""
    def _parse(value: Any):
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return None
        return None
    start, end = _parse(since), _parse(dt)
    if start is None or end is None:
        return "—"
    seconds = max(0.0, (end - start).total_seconds())
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"
    return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60):02d}m"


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


def _rate(rate: float | None) -> str:
    return f"${rate:g}/hr" if rate else "unknown"


def _money(cost: float | None) -> str:
    return f"${cost:.4f}" if cost is not None else "—"


def _empty(cols: int, message: str) -> str:
    return render("empty_row.html", {"cols": cols, "message": _esc(message)})


def _job_row(job: dict, *, with_cancel: bool) -> str:
    spec = job.get("spec", {})
    return render("job_row.html", {
        "name": _esc(job.get("name")), "kind": _esc(job["kind"]),
        "detail": _esc(spec.get("model") or spec.get("shape") or ""),
        "status": _esc(job["status"]),
        "target": _esc(job.get("pod_key") or job.get("instance_id") or "—"),
        "bar": _bar(job.get("progress_pct", 0)),
        "progress_pct": _esc(job.get("progress_pct", 0)),
        "age": _age(job.get("created_at")),
        "cancel_form": render("cancel_form.html", {"job_id": _esc(job["id"])}) if with_cancel else "",
    })


def render_dashboard(app: OrchestratorApp) -> str:
    state = app.state()
    # One table: orchestrator-managed pods first, then external ones
    # (deduped by instance id in state()), marked (unmanaged).
    now = datetime.now(timezone.utc)
    rows = []
    for p in state["pods"]:
        rows.append(render("pod_row.html", {
            "pod_key": _esc(p["pod_key"]), "model": _esc(p["model"]),
            "shape": _esc(p["shape"]), "status": _esc(p["status"]),
            "lifetime": _esc(p["lifetime"]), "jobs": f"{p['jobs_live']}/{p['jobs_total']}",
            "instance_id": _esc(p.get("instance_id") or "—"), "age": _age(p.get("created_at")),
            "rate": _rate(p["rate_per_hr"]), "cost": _money(p["cost"]),
            "action": "" if p["status"] == "terminated" else render(
                "terminate_form.html", {"pod_key": _esc(p["pod_key"])}),
        }))
    for p in state["external_pods"]:
        rows.append(render("external_pod_row.html", {
            "instance_id": _esc(p["instance_id"]), "model": _esc(p.get("model") or "—"),
            "shape": _esc(p["shape"]), "status": _esc(p["status"]),
            "age": _age(p.get("created_at")), "rate": _rate(p.get("cost_per_hr")),
            "cost": _money(_external_cost(p.get("created_at"), p.get("cost_per_hr"), now)),
        }))
    pending = "".join(_job_row(j, with_cancel=True) for j in state["pending"]) or _empty(8, "Nothing pending.")
    active = "".join(_job_row(j, with_cancel=True) for j in state["active"]) or _empty(8, "Nothing active.")
    agent_rows = "".join(render("agent_row.html", {
        "name_link": f'<a href="/job/{_esc(j["id"])}">{_esc(j.get("name"))}</a>',
        "model": _esc(j.get("spec", {}).get("model") or "—"),
        "status": _esc(j["status"]), "turns": _esc(j.get("turns", 0)),
        "context": _esc(_fmt_context(j.get("context_tokens", 0),
                                     estimated=j.get("context_estimated", False))),
        "last_report": _esc(j.get("last_report") or "—"),
        "updated_at": _age(j.get("updated_at")),
    }) for j in state["agents"]) or _empty(7, "No ML jobs.")
    finished = "".join(render("finished_row.html", {
        "name": _esc(j.get("name")), "kind": _esc(j["kind"]), "status": _esc(j["status"]),
        "finished_at": _fmt_dt(j.get("finished_at")), "error": _esc(j.get("error") or ""),
    }) for j in state["finished"]) or _empty(5, "Nothing finished yet.")

    model_opts = "".join(render("option.html", {"value": _esc(m), "label": _esc(m)}) for m in MODELS)
    seen_shapes: list[str] = []
    for info in MODELS.values():
        if info.shape not in seen_shapes:
            seen_shapes.append(info.shape)
    shape_opts = "".join(render("option.html", {"value": _esc(s), "label": _esc(s)}) for s in seen_shapes)
    sched, auto = state["scheduler_running"], state["auto_pod_creation"]
    return render("dashboard.html", {
        "archive_threshold_h": f"{state['archive_threshold_h']:g}",
        "scheduler_state": "RUNNING" if sched else "STOPPED",
        "auto_state": "ALLOWED" if auto else "DISALLOWED",
        "burn": f"{state['burn_per_hr']:g}",
        "sched_start_disabled": "disabled" if sched else "",
        "sched_stop_disabled": "" if sched else "disabled",
        "auto_on_disabled": "disabled" if auto else "",
        "auto_off_disabled": "" if auto else "disabled",
        "dry_run_note": render("note.html", {
            "message": "Dry-run backend: pods receive synthetic instance ids; "
                       "no real instances are created."}) if state["dry_run"] else "",
        "pod_rows": "".join(rows) or _empty(11, "No pods."),
        "pending_rows": pending, "active_rows": active, "finished_rows": finished,
        "agent_rows": agent_rows,
        "model_opts": model_opts, "shape_opts": shape_opts,
    })


def render_archive(app: OrchestratorApp) -> str:
    """Terminal jobs older than the archive threshold (default 24 h)."""
    state = app.state()
    agent_rows = "".join(render("agent_row.html", {
        "name_link": f'<a href="/job/{_esc(j["id"])}">{_esc(j.get("name"))}</a>',
        "model": _esc(j.get("spec", {}).get("model") or "—"),
        "status": _esc(j["status"]), "turns": _esc(j.get("turns", 0)),
        "context": _esc(_fmt_context(j.get("context_tokens", 0),
                                     estimated=j.get("context_estimated", False))),
        "last_report": _esc(j.get("last_report") or "—"),
        "updated_at": _age(j.get("updated_at")),
    }) for j in state["archived_agents"]) or _empty(7, "No archived agents.")
    finished = "".join(render("finished_row.html", {
        "name": _esc(j.get("name")), "kind": _esc(j["kind"]), "status": _esc(j["status"]),
        "finished_at": _fmt_dt(j.get("finished_at")), "error": _esc(j.get("error") or ""),
    }) for j in state["archived"]) or _empty(5, "Nothing archived yet.")
    return render("archive.html", {
        "threshold_h": _esc(f"{state['archive_threshold_h']:g}"),
        "agent_rows": agent_rows, "finished_rows": finished,
    })


def render_ml_job(app: OrchestratorApp, job_id: str) -> str:
    """One ML job, inspected: input, trajectory, output.

    Raises ``JobError`` for an unknown id and ``ValueError`` for a non-ML
    job; the handler turns both into a 404 page.
    """
    job = app.store.get_job(job_id)
    if job.kind is not JobKind.ML:
        raise ValueError(f"job {job_id} is a {job.kind.value} job, not an ML job")
    spec = job.spec
    ctx = app.store.get_ml_context(job_id)
    message_rows = "".join(render("message_row.html", {
        "index": i + 1, "role": _esc(m.role),
        "tool_name": f" ({_esc(m.name)})" if m.name else "",
        "elapsed": _elapsed(m.created_at, job.created_at),
        "content": _esc(_pretty(m.content)),
    }) for i, m in enumerate(ctx.messages)) or _empty(4, "No messages yet.")
    report_rows = "".join(render("report_row.html", {
        "at": _age(r.get("at")), "progress_pct": _esc(r.get("progress_pct") or "—"),
        "message": _esc(r.get("message", "")),
    }) for r in ctx.state.get("status_reports", [])) or _empty(3, "No status reports yet.")
    trace_rows = "".join(render("trace_row.html", {
        "turn": _esc(e.get("turn")),
        "action": _esc(json.dumps(e.get("action"), ensure_ascii=False)
                       if e.get("action") is not None else "— (discarded)"),
        "reasoning": _esc(e.get("reasoning") or "—"),
        "reply": _esc(_pretty(e.get("reply") or "")),
    }) for e in ctx.state.get("trace", [])) or _empty(4, "No trace recorded yet.")
    children = [j for j in app.store.list_jobs() if j.parent_job_id == job_id]
    child_rows = "".join(render("child_row.html", {
        "name": _esc(j.name), "kind": _esc(j.kind.value), "status": _esc(j.status.value),
        "progress_pct": _esc(j.progress_pct), "instance_id": _esc(j.instance_id or "—"),
        "error": _esc(j.error or ""),
    }) for j in children) or _empty(6, "No child jobs.")
    workspace = (f"{app.agent_runtime.agents_root / job_id / 'workspace'}"
                 if app.agent_runtime else "— (no agent runtime configured)")
    return render("ml_job.html", {
        "id": _esc(job.id), "id_short": _esc(job.id[:8]), "name": _esc(job.name),
        "status": _esc(job.status.value), "model": _esc(spec.model),
        "pod_key": _esc(job.pod_key or "—"), "instance_id": _esc(job.instance_id or "—"),
        "owner_id": _esc(job.owner_id), "created_at": _fmt_dt(job.created_at),
        "updated_at": _fmt_dt(job.updated_at), "bar": _bar(job.progress_pct),
        "progress_pct": _esc(job.progress_pct),
        "prompt": _esc(spec.prompt), "system_prompt": _esc(spec.system_prompt or "—"),
        "max_turns": _esc(spec.max_turns or "—"),
        "allowed_tools": _esc(", ".join(spec.allowed_tools) or "all"),
        "inputs": _esc(", ".join(spec.inputs) or "—"), "output_dir": _esc(spec.output_dir or "—"),
        "workspace": _esc(workspace),
        "turn_count": len(ctx.messages), "version": ctx.version,
        "message_rows": message_rows, "trace_rows": trace_rows,
        "trace_count": len(ctx.state.get("trace", [])),
        "summary": _esc(ctx.summary or "—"),
        "report_rows": report_rows, "child_rows": child_rows,
    })


def _deliveries_summary(deliveries: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> str:
    if not deliveries:
        return "—"
    parts = []
    for d in deliveries:
        parts.append(f"{_esc(d.get('subscriber', '?'))}:{'ok' if d.get('ok') else 'failed'}")
    return ", ".join(parts)


def render_notifications(app: OrchestratorApp) -> str:
    all_notifications = app.store.list_notifications(limit=50)
    pending, sent = [], []
    for n in all_notifications:
        row = {"created_at": _fmt_dt(n.created_at), "event": _esc(n.event.value),
               "message": _esc(n.message), "job_id": _esc(n.job_id or "—")}
        if n.status == "sent":
            sent.append(render("notification_row.html",
                               {**row, "status": _esc(n.status)}))
        else:
            pending.append(render("pending_row.html", {
                **row, "deliveries": _deliveries_summary(n.deliveries),
                "retry_form": render("retry_form.html", {"notification_id": _esc(n.id)})}))
    subs = []
    for s in app.router.subscribers():
        subs.append(render("subscriber_row.html", {
            "name": _esc(s.name), "channel": _esc(s.channel.value), "target": _esc(s.target or "—"),
            "events": _esc(", ".join(s.events) or "all"), "kinds": _esc(", ".join(s.kinds) or "both"),
            "min_progress_pct": s.min_progress_pct, "enabled": "yes" if s.enabled else "no",
            "actions": render("subscriber_action.html", {
                "sub_id": _esc(s.id),
                "toggle_value": "off" if s.enabled else "on",
                "toggle_label": "Disable" if s.enabled else "Enable"}),
        }))
    return render("notifications.html", {
        "pending_rows": "".join(pending) or _empty(6, "No pending notifications."),
        "sent_rows": "".join(sent) or _empty(5, "Nothing sent yet."),
        "subscriber_rows": "".join(subs) or _empty(8, "No subscribers yet."),
        "event_checks": "".join(render("checkbox.html", {
            "name": "events", "value": _esc(ev.value), "label": _esc(ev.value)})
            for ev in Event),
        "kind_checks": "".join(render("checkbox.html", {
            "name": "kinds", "value": _esc(k.value), "label": _esc(k.value)})
            for k in JobKind),
    })


def _error_page(message: str) -> bytes:
    return render("error.html", {"message": _esc(message)}).encode()


# ------------------------------------------------------------------ HTTP ---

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
            elif urlparse(self.path).path == "/api/notifications":
                query = parse_qs(urlparse(self.path).query)
                jobs = app.store.list_notifications(
                    job_id=query.get("job_id", [None])[0],
                    limit=int(query.get("limit", ["50"])[0]))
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
                    payload = {"job": job.to_dict(),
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
            length = int(self.headers.get("Content-Length") or 0)
            parsed = parse_qs(self.rfile.read(length).decode())
            form = {k: v[0] for k, v in parsed.items()}
            try:
                self._dispatch(action, form, parsed)
            except (ValueError, JobError) as exc:
                self._send(_error_page(str(exc)), "text/html; charset=utf-8", 400)
                return
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()

        def _dispatch(self, action: str, form: dict[str, str],
                      multi: dict[str, list[str]]) -> None:
            if action == "scheduler":
                app.set_scheduler_running(form["value"] == "start")
            elif action == "archive-threshold":
                app.set_archive_threshold_h(float(form["hours"]))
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
                app.cancel_job(form["job_id"])
            elif action == "add-subscriber":
                app.router.add_subscriber(
                    name=form["name"], channel=Channel(form["channel"]),
                    target=form.get("target") or None,
                    events=tuple(multi.get("events", ())),
                    kinds=tuple(multi.get("kinds", ())),
                    min_progress_pct=int(form.get("min_progress_pct") or 10))
            elif action == "toggle-subscriber":
                app.router.set_enabled(form["sub_id"], form["value"] == "on")
            elif action == "delete-subscriber":
                app.router.remove(form["sub_id"])
            elif action == "retry-notification":
                app.router.retry(form["notification_id"])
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

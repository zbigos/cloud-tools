"""The orchestrator daemon: a scheduler tick plus a plain-HTML control UI.

Stdlib only (``http.server``). The daemon *sits and chills*: it reads the
:class:`JobStore`, and on each tick (when the scheduler is started) assigns
queued ML jobs to pods, provisions pods through a :class:`PodBackend`, and
retires pods whose lifetime has run out. The default backend is dry-run —
it hands out synthetic instance ids and creates nothing real. CPU jobs run
on real pods if there is a ``cpu_executor``. The web UI (``web/``) calls the
methods here.

What an operator can do:

- start/stop the scheduler (persisted in the ``meta`` table),
- allow/disallow *automatic* pod creation for queued jobs (CPU jobs wait for it too),
- kick off a pod by hand (model, shape, lifetime, capacity) and assign
  every pending job for that model to it,
- terminate a pod, cancel a job, queue a new ML or CPU job.

``GET /api/state`` returns the same view as JSON.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from .cpu_jobs import files as cpu_files
from . import settings
from .agent import AgentRuntime
from .cpu import CPUJobSpec
from .cpu_jobs.follow import CpuJobs
from .money.deadlines import Deadlines
from .cpu_jobs.discover import ExternalPod
from .cpu_jobs.dispatch import Dispatcher
from .cpu_jobs.executor import PodctlExecutor
from .heartbeat import Heartbeat
from .money.ledger import Ledger
from .ml import MLJobSpec
from .notifications import Event, Router
from .cpu_jobs.pod_listing import PodListing
from .cpu_jobs.podctl_client import PodctlClient
from .pods import Pod, PodSpec, PodStatus
from .cpu_jobs.reconcile import count_running, settle_untracked
from .schema import Job, JobKind, JobStatus, LifetimeMode
from .scheduler import DryRunBackend, PodBackend, Scheduler
from .web.state_view import build_state
from .store import JobStore
from .web.handler import make_handler, make_server

__all__ = ["AUTO_POD_KEY", "SCHEDULER_KEY", "DryRunBackend", "OrchestratorApp", "PodBackend",
           "make_handler", "make_server"]

SCHEDULER_KEY = "scheduler_running"
AUTO_POD_KEY = "auto_pod_creation"


# ------------------------------------------------------------------- app ---

class OrchestratorApp(Scheduler):
    """The daemon without its process and web server: the scheduler plus what an operator can do.

    All status changes go through :meth:`_transition`. The web handlers and the scheduler thread share
    one instance."""

    def __init__(self, store: JobStore, *, backend: PodBackend | None = None,
                 owner_id: str = "operator", tick_seconds: float = 5.0,
                 discover: Callable[[], list[ExternalPod]] | None = None,
                 discovery_ttl: float = 30.0,
                 cpu_executor: PodctlExecutor | None = None,
                 agent_runtime: AgentRuntime | None = None,
                 podctl: PodctlClient | None = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.podctl = podctl or (cpu_executor.client if cpu_executor else PodctlClient())
        super().__init__(store=store, router=Router(store),
                         backend=backend if backend is not None else DryRunBackend(), owner_id=owner_id,
                         listing=PodListing(self.podctl, discover, discovery_ttl),
                         heartbeat=Heartbeat(store, tick_seconds), agent_runtime=agent_runtime)
        self.tick_seconds = tick_seconds
        self.cpu_executor = cpu_executor
        self.ledger = Ledger(store)
        self.cpu_jobs: CpuJobs | None = None
        if cpu_executor is not None:
            self.cpu_jobs = CpuJobs(store, self.ledger, cpu_executor, transition=self._transition,
                                    notify_progress=self.notify_progress, listing=self.listing.this_tick,
                                    clock=clock)
            self.dispatcher = Dispatcher(store, self.ledger, self.cpu_jobs,
                                         Deadlines(store, self.ledger, self.podctl, clock), cpu_executor,
                                         listing=self.listing.cached, transition=self._transition, clock=clock)
            settle_untracked(store, self.ledger, transition=self._transition, clock=clock)

    def running_cpu_jobs(self) -> int:
        """How many podctl processes are at work, whoever started them."""
        return count_running(self.ledger, self.cpu_jobs) if self.cpu_jobs else 0

    @property
    def dry_run(self) -> bool:
        """Are serving pods only pretended? CPU jobs can be real all the same."""
        return isinstance(self.backend, DryRunBackend)

    # -- control flags (persisted in meta) -----------------------------------
    def scheduler_running(self) -> bool:
        """Has the operator started the scheduler? Not whether it works; see ``heartbeat``."""
        return self.store.get_setting(SCHEDULER_KEY, "0") == "1"

    def set_scheduler_running(self, running: bool) -> None:
        """Applies from the next tick, and survives a restart."""
        self.store.set_setting(SCHEDULER_KEY, "1" if running else "0")

    def auto_pod_creation(self) -> bool:
        """May queued jobs get pods by themselves? CPU jobs wait for this as well."""
        return self.store.get_setting(AUTO_POD_KEY, "0") == "1"

    def set_auto_pod_creation(self, enabled: bool) -> None:
        """Applies from the next tick, and survives a restart."""
        self.store.set_setting(AUTO_POD_KEY, "1" if enabled else "0")

    def archive_threshold_h(self) -> float:
        """Terminal jobs older than this many hours move to the Archive tab."""
        return settings.get(self.store, "archive_threshold_h")

    def set_archive_threshold_h(self, hours: float) -> None:
        """Raises ``ValueError`` if it is out of range."""
        settings.put(self.store, "archive_threshold_h", str(hours))

    def max_in_flight_ml(self) -> int:
        """Cap on agent jobs running at once: the serving GPU overloads with more than one
        image-heavy job, whoever queued them."""
        return int(settings.get(self.store, "max_in_flight_ml"))

    def set_max_in_flight_ml(self, value: int) -> None:
        """Raises ``ValueError`` if it is out of range."""
        settings.put(self.store, "max_in_flight_ml", str(value))

    # -- notifications -----------------------------------------------------------
    def _transition(self, job_id: str, status: JobStatus, *, error: str | None = None,
                    exit_code: int | None = None) -> Job:
        """Move a job and, if that changed anything, tell subscribers. All transitions go here."""
        before = self.store.get_job(job_id).status
        job = self.store.update_status(job_id, status, error=error, exit_code=exit_code)
        if before is status:
            return job
        self.router.emit(Event.JOB_STATUS, f"job {job.name or job_id} ({job.kind.value}) -> {status.value}",
                         job_id=job.id, kind=job.kind,
                         payload={"status": status.value, "progress_pct": job.progress_pct,
                                  "pod_key": job.pod_key, "instance_id": job.instance_id})
        return job

    def notify_progress(self, job_id: str, progress_pct: float) -> Job:
        """Store a job's progress and tell subscribers. Raises if the job is already over."""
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

    # -- operator actions --------------------------------------------------------
    def terminate_pod(self, pod_key: str) -> Pod:
        """Destroy a pod. If the provider doesn't confirm, the pod stays listed and this raises."""
        pod = self.store.get_pod(pod_key)
        if pod.status is PodStatus.TERMINATED:
            return pod
        if pod.instance_id and pod.provider != "dryrun":
            self.podctl.destroy(pod.instance_id)
            self.listing.forget(pod.instance_id)
        else:
            self.backend.destroy(pod)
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
            if isinstance(job.spec, MLJobSpec) and job.spec.model == model and job.pod_key is None:
                self.store.assign_pod(job.id, pod.pod_key)
                assigned += 1
        self.router.emit(Event.POD_CREATED,
                         f"pod {pod.pod_key} ({model}, {shape}) created, {assigned} pending job(s) assigned",
                         payload={"pod_key": pod.pod_key, "model": model, "shape": shape,
                                  "assigned": assigned})
        return pod

    def create_ml_job(self, *, prompt: str, model: str, system_prompt: str | None = None,
                      max_turns: int | None = None) -> Job:
        """Queue an agent job for the operator."""
        return self._emit_job_queued(self.store.create_job(
            MLJobSpec(prompt=prompt, model=model, system_prompt=system_prompt or None,
                      max_turns=max_turns),
            owner_id=self.owner_id))

    def create_cpu_job(self, *, shape: str, image: str, command: str) -> Job:
        """Queue a CPU job for the operator. It has no budget, only the default time limit."""
        return self._emit_job_queued(self.store.create_job(
            CPUJobSpec(shape=shape, image=image, command=command), owner_id=self.owner_id))

    def cancel_job(self, job_id: str) -> Job:
        """Cancel a job. A running CPU job's podctl is told to destroy its pod and quit; the
        scheduler makes sure that it did, so this returns without waiting."""
        job = self.store.get_job(job_id)
        if not job.is_terminal:
            job = self._transition(job_id, JobStatus.CANCELLED)
        run = self.ledger.get(job_id)
        if run is None or not run.is_open:
            cpu_files.discard_files(job)
        elif self.cpu_jobs is not None:
            self.cpu_jobs.processes.stop(job)
        return job

    # -- view --------------------------------------------------------------------
    def external_pods(self) -> list[ExternalPod]:
        """Pods podctl sees, at most ``discovery_ttl`` seconds old."""
        return self.listing.cached()

    def state(self) -> dict[str, Any]:
        """Everything the dashboard shows, as JSON types."""
        return build_state(self)

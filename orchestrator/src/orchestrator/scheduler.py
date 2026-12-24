"""One pass of the scheduler: what :class:`~orchestrator.server.OrchestratorApp` does per tick.

CPU jobs are handled by ``cpu_jobs/dispatch.py``. This module runs the stages of a tick in
order, and looks after serving pods and agent jobs.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Protocol

from .agent import AgentRuntime
from .catalog import MODELS
from .cpu_jobs.dispatch import Dispatcher
from .cpu_jobs.discover import ExternalPod
from .heartbeat import Heartbeat
from .ml import MLJobSpec
from .notifications import Event, Router
from .cpu_jobs.pod_listing import PodListing
from .pods import Pod, PodSpec, PodStatus
from .schema import Job, JobKind, JobStatus, LifetimeMode
from .store import JobStore

log = logging.getLogger(__name__)


class PodBackend(Protocol):
    """Creates and destroys the pods that serve models. CPU jobs don't go through this."""

    def provision(self, pod: Pod) -> str:
        """Create the pod's instance and return its instance id."""
        ...

    def destroy(self, pod: Pod) -> None:
        """Destroy the pod's instance. Raises if that can't be confirmed."""


class DryRunBackend:
    """Creates nothing. Pods get synthetic ids so the state machine runs."""

    def provision(self, pod: Pod) -> str:
        """A made-up instance id."""
        return f"dryrun-{pod.pod_key}"

    def destroy(self, pod: Pod) -> None:
        """Nothing to do: there is no instance."""


class Scheduler(ABC):
    """The scheduling half of the app. What it asks of the other half is abstract here."""

    def __init__(self, *, store: JobStore, router: Router, backend: PodBackend, owner_id: str,
                 listing: PodListing, heartbeat: Heartbeat, agent_runtime: AgentRuntime | None) -> None:
        self.store = store
        self.router = router
        self.backend = backend
        self.owner_id = owner_id
        self.listing = listing
        self.heartbeat = heartbeat
        self.agent_runtime = agent_runtime  # None: agent jobs get a pod, but nothing drives them
        self.dispatcher: Dispatcher | None = None  # None: CPU jobs stay queued
        self._lock = threading.Lock()  # one tick at a time
        self._ml_workers: set[str] = set()  # agent jobs with a live runtime thread

    @abstractmethod
    def scheduler_running(self) -> bool:
        """Has the operator started the scheduler?"""

    @abstractmethod
    def auto_pod_creation(self) -> bool:
        """May jobs get pods without the operator's help?"""

    @abstractmethod
    def max_in_flight_ml(self) -> int:
        """How many agents may use the model at once."""

    @abstractmethod
    def external_pods(self) -> list[ExternalPod]:
        """The pods ``podctl`` lists, possibly from a cache."""

    @abstractmethod
    def terminate_pod(self, pod_key: str) -> Pod:
        """Destroy a serving pod and end its jobs. Raises if the provider doesn't confirm."""

    @abstractmethod
    def _transition(self, job_id: str, status: JobStatus, *, error: str | None = None,
                    exit_code: int | None = None) -> Job:
        """Move a job to another status and tell subscribers."""

    def tick(self) -> None:
        """One pass. While the scheduler is stopped nothing new starts, but CPU jobs that
        are already running are still followed, cancelled and kept inside their budget.

        A stage that fails is logged and remembered, and the others still run."""
        with self._lock:
            self.listing.begin_tick()
            stages: list[Callable[[], None]] = []
            if self.dispatcher is not None:
                stages.append(self.dispatcher.follow)
            if self.scheduler_running():
                # Twice: the second pass catches pods created by the first, and advances their jobs.
                stages += [self._provision_pods, self._assign_queued_ml_jobs] * 2
                stages.append(self._retire_pods)
                # CPU jobs each need a fresh instance, so they wait for the operator's go-ahead too.
                if self.dispatcher is not None and self.auto_pod_creation():
                    stages.append(self.dispatcher.launch)
                stages.append(self._start_ml_jobs)
            for stage in stages:
                try:
                    stage()
                except Exception as e:
                    log.exception("%s failed; trying again next tick", stage.__name__)
                    self.heartbeat.failed(stage.__name__, e)
            self.heartbeat.beat()

    def _assign_queued_ml_jobs(self) -> None:
        # Queued jobs may need a pod; provisioning jobs just need their pod to be up.
        for job in (self.store.list_jobs(kind=JobKind.ML, status=JobStatus.QUEUED)
                    + self.store.list_jobs(kind=JobKind.ML, status=JobStatus.PROVISIONING)):
            try:
                self._assign(job)
            except Exception as e:  # one job must not hold up the others
                log.exception("assigning ML job %s failed; trying again next tick", job.id)
                self.heartbeat.failed(f"assigning job {job.id}", e)

    def _assign(self, job: Job) -> None:
        assert isinstance(job.spec, MLJobSpec)
        pod = self.store.get_pod(job.pod_key) if job.pod_key else None
        if pod is None or pod.is_terminal:
            if not self.auto_pod_creation():
                return
            # Attach to a managed pod with a free slot, else adopt a running external one. If
            # nothing serves this model the job waits: we never invent a pod record for an
            # instance that doesn't exist.
            pod = self.store.find_pod_for(job.spec.model) or self._adopt_external_pod(job)
            if pod is None:
                return
            self.store.assign_pod(job.id, pod.pod_key)
        # Assigned jobs advance queued -> provisioning -> running once the pod is up.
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
        assert isinstance(job.spec, MLJobSpec)
        if job.spec.model not in MODELS:
            return None
        info = MODELS[job.spec.model]
        adopted = {p.instance_id for p in self.store.list_pods() if p.instance_id and not p.is_terminal}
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
                self._retire(pod)
            elif pod.lifetime is LifetimeMode.TERMINATE_WHEN_DONE:
                jobs = self.store.jobs_by_pod(pod.pod_key)
                if jobs and all(j.is_terminal for j in jobs):
                    self._retire(pod)

    def _retire(self, pod: Pod) -> None:
        try:
            self.terminate_pod(pod.pod_key)
        except Exception as e:  # it stays listed as running, so the next tick tries again
            log.error("could not retire pod %s: %s", pod.pod_key, e)

    def _start_ml_jobs(self) -> None:
        """Launch an agent-runtime worker per RUNNING ML job (if configured).

        No-op without an ``agent_runtime``: ML jobs still advance
        queued -> provisioning -> running, they just have no agent driving
        them yet. The runtime works in a sealed local sandbox, so starting
        it needs no instance; gating is only the scheduler flag (checked in
        :meth:`tick`). CPU jobs the agent spawns are gated separately by
        ``auto_pod_creation``.
        """
        if self.agent_runtime is None:
            return
        # Global in-flight cap: the serving GPU overloads with several
        # image-heavy jobs at once, and jobs queued via the UI must
        # obey the same limit as driver-scheduled ones. Excess RUNNING
        # jobs simply wait for a free slot on a later tick.
        in_flight = sum(not self.store.waits_for_child(job_id) for job_id in list(self._ml_workers))
        cap = self.max_in_flight_ml()
        for job in self.store.list_jobs(kind=JobKind.ML, status=JobStatus.RUNNING):
            if job.id in self._ml_workers:
                continue
            if in_flight >= cap:
                break
            self._ml_workers.add(job.id)
            in_flight += not self.store.waits_for_child(job.id)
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

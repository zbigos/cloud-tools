"""Decides which queued CPU jobs start now, and spaces out launches.

RunPod reacts badly to a burst of create calls, so at most ``launch_batch`` pods start per
tick and ``max_cpu_pods`` exist at once. A job also waits while it doesn't fit into the
account's limits (``quota.py``). When a launch fails for lack of capacity the job goes back to
the queue and *all* launches pause for a while, longer each time.
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from .. import settings
from ..money.budget import Slot
from ..cpu import CPUJobSpec
from .discover import ExternalPod
from .files import discard_files
from .follow import CpuJobs, Transition
from ..money.deadlines import Deadlines, slot_for
from .executor import PodctlExecutor
from ..money.ledger import CpuRun, Ledger, RunState
from .podctl_client import PodctlError
from ..money.pools import budget_holder
from .quota import LIMITS, Quota
from .run_dir import RunProgress
from ..schema import Job, JobKind, JobStatus, LifetimeMode
from ..store import JobStore

log = logging.getLogger(__name__)

BACKOFF_KEY = "launch_backoff"
BACKOFF_FIRST_S = 30.0
BACKOFF_MAX_S = 300.0
MAX_FAILURES = 6
PRICE_TTL = timedelta(minutes=10)
PRICE_RETRY = timedelta(minutes=1)


class Dispatcher:
    """Starts queued CPU jobs, and queues them again when there was no capacity.

    The scheduler calls :meth:`follow` on every tick and :meth:`launch` only while it may start pods."""

    def __init__(self, store: JobStore, ledger: Ledger, jobs: CpuJobs, deadlines: Deadlines,
                 executor: PodctlExecutor, *, listing: Callable[[], list[ExternalPod]],
                 transition: Transition, clock: Callable[[], datetime],
                 jitter: Callable[[], float] = lambda: random.uniform(0.8, 1.2)) -> None:
        self._store = store
        self._ledger = ledger
        self._jobs = jobs
        self._deadlines = deadlines
        self._executor = executor
        self._listing = listing  # all pods of the account, as far as known
        self._transition = transition
        self._clock = clock
        self._jitter = jitter
        self._prices: dict[tuple[str, bool], tuple[datetime, float | PodctlError | None]] = {}
        self._holders: dict[str, str | None] = {}  # by job id; a job's ancestors never change

    # -- every tick ----------------------------------------------------------
    def follow(self) -> None:
        """Look after everything that runs. Also done while the scheduler is stopped."""
        for run in self._ledger.open_runs():
            try:
                if (failed := self._jobs.follow(run)) is not None:
                    self._queue_again(run.job_id, failed)
            except Exception:
                log.exception("following CPU job %s failed; trying again next tick", run.job_id)
        for budget_job_id in sorted({r.budget_job_id for r in self._ledger.open_runs() if r.budget_job_id}):
            try:
                self._tend(self._store.get_job(budget_job_id))
            except Exception:
                log.exception("adjusting deadlines for agent %s failed; trying again next tick", budget_job_id)

    def _tend(self, holder: Job) -> None:
        for job_id in self._deadlines.tend(holder, lambda: self._slots(self._queued(), holder.id)):
            self._jobs.processes.stop(self._transition(job_id, JobStatus.FAILED,
                                                       error="budget exhausted: there is no money left for this pod"))

    def launch(self) -> None:
        """Start queued jobs, oldest first, as far as limits, budgets and capacity allow."""
        now = self._clock()
        if now < self._backoff()[1]:
            return
        room = int(settings.get(self._store, "max_cpu_pods")) - len(self._ledger.open_runs())
        batch = min(room, int(settings.get(self._store, "launch_batch")))
        waiting = self._queued() if batch > 0 else []
        if not waiting:
            return
        quota = self._quota()
        for job in list(waiting):
            if batch <= 0:
                break
            try:
                if self._try(job, now, waiting, quota):
                    waiting.remove(job)
                    batch -= 1
            except Exception as e:
                log.exception("launching CPU job %s failed; trying again next tick", job.id)
                self._ledger.update(job.id, note=f"could not be launched: {e}")

    def _quota(self) -> Quota:
        """What is in use. The list of pods can be a little old, or older if ``podctl ls`` fails.
        That is good enough: the provider has the last word, and then the job is queued again."""
        runs = [(run, self._store.get_job(run.job_id).spec) for run in self._ledger.open_runs()]
        return Quota({what: int(settings.get(self._store, key)) for what, key in LIMITS.items()}, self._listing(),
                     [(run, spec.shape) for run, spec in runs if isinstance(spec, CPUJobSpec)])

    def _try(self, job: Job, now: datetime, waiting: list[Job], quota: Quota) -> bool:
        holder_id = self._holder_id(job)
        run = self._ledger.ensure(job.id, holder_id)
        if run.is_open or run.not_before is not None and run.not_before > now:
            return False
        if run.state is RunState.CLOSED:  # an operator queued a finished job again
            run = self._ledger.set_aside(run, now, failures=0, note=None)
        spec = job.spec
        assert isinstance(spec, CPUJobSpec)
        if reason := quota.never(spec.shape):
            return self._refuse(job, reason)
        if reason := quota.wait(spec.shape):
            quota.promise(spec.shape)
            return self._wait(run, reason)
        if self._start(job, spec, run, holder_id, waiting):
            quota.take(spec.shape)
            return True
        return False

    def _start(self, job: Job, spec: CPUJobSpec, run: CpuRun, holder_id: str | None, waiting: list[Job]) -> bool:
        """Launch a job that fits into the account, if its budget allows."""
        if holder_id is None:
            seconds = spec.lifetime_bound_s or self._executor.default_max_runtime_s
            return self._jobs.launch(job, run, rate=None, seconds=seconds)
        if spec.lifetime is LifetimeMode.NO_TERMINATE:
            return self._refuse(job, "an agent's CPU job can't use no_terminate: it would never stop billing")
        try:
            rate = self._price(spec)
        except PodctlError as e:
            return self._wait(run, f"waiting: can't get the price of {spec.shape}: {e}")
        if rate is None:
            return self._refuse(job, f"the price of {spec.shape} is unknown, so it can't be charged to a budget")
        queued = [s for s in self._slots(waiting, holder_id) if s.key != job.id]
        verdict = self._deadlines.admit(self._store.get_job(holder_id), slot_for(job, rate, self._clock()), queued)
        if verdict.seconds is not None:
            return self._jobs.launch(job, run, rate=rate, seconds=verdict.seconds)
        return self._refuse(job, verdict.reason) if verdict.never else self._wait(run, verdict.reason)

    def _wait(self, run: CpuRun, reason: str) -> bool:
        if reason != run.note:
            self._ledger.update(run.job_id, note=reason)
        return False

    def _refuse(self, job: Job, reason: str) -> bool:
        discard_files(self._transition(job.id, JobStatus.FAILED, error=reason))
        return False

    # -- the queue -----------------------------------------------------------
    def _queued(self) -> list[Job]:
        return self._store.list_jobs(kind=JobKind.CPU, status=JobStatus.QUEUED)

    def _holder_id(self, job: Job) -> str | None:
        if job.id not in self._holders:
            holder = budget_holder(self._store, job)
            self._holders[job.id] = holder.id if holder else None
        return self._holders[job.id]

    def _slots(self, waiting: list[Job], holder_id: str) -> list[Slot]:
        """What the budget's queued jobs will want, as far as their price is known."""
        slots = []
        for job in waiting:
            assert isinstance(job.spec, CPUJobSpec)
            if self._holder_id(job) != holder_id:
                continue
            try:
                rate = self._price(job.spec)
            except PodctlError:
                continue
            if rate is not None:
                slots.append(slot_for(job, rate, self._clock()))
        return slots

    def _price(self, spec: CPUJobSpec) -> float | None:
        """Cached: one call per shape every ten minutes, or every minute while it fails."""
        key, now = (spec.shape, spec.spot), self._clock()
        asked_at, answer = self._prices.get(key, (None, None))
        if asked_at is None or now - asked_at > (PRICE_RETRY if isinstance(answer, PodctlError) else PRICE_TTL):
            try:
                answer = self._executor.client.price(spec.shape, spot=spec.spot)
            except PodctlError as e:
                answer = e
            self._prices[key] = (now, answer)
        if isinstance(answer, PodctlError):
            raise answer
        return answer

    # -- no capacity ---------------------------------------------------------
    def _queue_again(self, job_id: str, failed: RunProgress) -> None:
        """An attempt ended without a pod. The queue takes the job back, or gives up on it."""
        run, now = self._ledger.get(job_id), self._clock()
        assert run is not None
        lost = failed.error_kind == "lost"  # our fault, not the provider's: no need to back off
        # At the account's limit a job waits for as long as it takes. It is not a failed attempt.
        failures = run.failures + (0 if lost or failed.error_kind == "limit" else 1)
        ended = failed.destroyed_at or run.started_at or now
        if failures >= MAX_FAILURES:
            discard_files(self._transition(job_id, JobStatus.FAILED,
                                           error=f"gave up after {failures} attempts: {failed.error}"))
            self._ledger.close(run, ended)
            return
        self._transition(job_id, JobStatus.QUEUED)
        until = now if lost else self._pause(now)
        self._ledger.set_aside(run, ended, failures=failures, not_before=until,
                               note=f"attempt {run.attempts} failed, next one after {until:%H:%M:%S} UTC: "
                                    f"{failed.error}")

    def _backoff(self) -> tuple[int, datetime]:
        """How many pauses there were in a row, and when the last one ends."""
        try:
            stored = json.loads(self._store.get_setting(BACKOFF_KEY) or "")
            return int(stored["count"]), datetime.fromisoformat(stored["until"])
        except (ValueError, KeyError, TypeError):
            return 0, datetime.min.replace(tzinfo=timezone.utc)

    def _pause(self, now: datetime) -> datetime:
        """Pause all launches. Failures from the same burst share one pause."""
        count, until = self._backoff()
        if now < until:
            return until
        if now - until > timedelta(seconds=2 * BACKOFF_MAX_S):
            count = 0  # that was another time
        delay = min(BACKOFF_MAX_S, BACKOFF_FIRST_S * 2 ** count) * self._jitter()
        until = now + timedelta(seconds=min(BACKOFF_MAX_S, max(BACKOFF_FIRST_S, delay)))
        self._store.set_setting(BACKOFF_KEY, json.dumps({"count": count + 1, "until": until.isoformat()}))
        return until

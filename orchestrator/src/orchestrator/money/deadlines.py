"""Keeps an agent's CPU pods inside its budget, with as few provider calls as possible.

The rule that always holds, for each budget:

    spent so far + sum of (rate x time until the deadline the provider holds) <= budget

so if the scheduler dies, the pods stop by themselves before the money runs out. What a
pod is *entitled* to (``budget.allocate``) is only worked out locally:

- **a pod finishes**: nothing is sent; the others' entitlements simply grow;
- **later deadlines are pushed lazily**, when a pod gets close to the one it has. Late is
  always safe. The margin is what lets a pod outlive a scheduler restart;
- **earlier deadlines are pushed eagerly**, but only to make room for something, and
  confirmed before that something happens.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from .. import settings
from .budget import Slot, allocate, cost
from ..cpu import CPUJobSpec
from .ledger import CpuRun, Ledger
from ..cpu_jobs.podctl_client import PodctlClient, PodctlError
from .pools import Pool, budget_total
from ..schema import Job, JobStatus, LifetimeMode
from ..store import JobStore

log = logging.getLogger(__name__)

EXTEND_WHEN_LEFT = timedelta(minutes=15)   # or a quarter of the time it was last given, if that is more
WORTH_EXTENDING = timedelta(minutes=10)
LAST_CALL = timedelta(minutes=5)           # this close to the end, take a smaller extension too
SMALLEST_EXTENSION = timedelta(minutes=1)
KEEP_WHEN_SHORTENING = timedelta(hours=1)  # or half its share: one deep cut beats many small ones, and is undone lazily
LAUNCH_SLACK_S = 30                        # between our clock and the deadline podctl sets
RETRY_AFTER = timedelta(minutes=1)
NEGLIGIBLE_USD = 1e-6
MOVABLE = {JobStatus.PROVISIONING, JobStatus.SETUP, JobStatus.RUNNING, JobStatus.COLLECTING}


@dataclass(frozen=True)
class Admission:
    """May a new pod start now? ``seconds`` is its time if so; ``never`` means don't ask again."""

    seconds: int | None = None
    reason: str = ""
    never: bool = False


class Deadlines:
    """Decides how long each pod of a budget may run, and moves the provider's deadlines.

    :class:`~orchestrator.cpu_jobs.dispatch.Dispatcher` asks :meth:`admit` before it starts a pod and calls
    :meth:`tend` on every tick."""

    def __init__(self, store: JobStore, ledger: Ledger, client: PodctlClient, clock: Callable[[], datetime]) -> None:
        self._store = store
        self._ledger = ledger
        self._client = client
        self._clock = clock
        self._retry_at: dict[str, datetime] = {}
        self._problems: dict[str, str] = {}  # by budget: why its last launch had to be put off
        self._jobs: dict[str, Job] = {}  # read once per look at a pool

    def pool(self, holder: Job) -> Pool:
        """The budget that ``holder`` holds, as it stands now."""
        self._jobs.clear()
        return Pool(budget_total(self._store, holder), self._ledger.pool(holder.id), self._clock())

    def _job(self, job_id: str) -> Job:
        if job_id not in self._jobs:
            self._jobs[job_id] = self._store.get_job(job_id)
        return self._jobs[job_id]

    # -- entitlements --------------------------------------------------------
    def _movable(self, run: CpuRun, now: datetime) -> bool:
        """Can its deadline still be changed? Not before it exists, nor once it is being destroyed."""
        if not run.is_open or run.instance_id is None or run.stop_at is None or run.stop_at <= now:
            return False
        return self._job(run.job_id).status in MOVABLE

    def _slot(self, run: CpuRun) -> Slot:
        spec = self._job(run.job_id).spec
        return Slot(run.job_id, run.rate_per_hr or 0.0, cap_at(spec, run.started_at))

    def _entitlements(self, pool: Pool, movable: Sequence[CpuRun], extra: Sequence[Slot]) -> dict[str, datetime]:
        ids = {r.job_id for r in movable}
        fixed = sum(r.held(pool.now) for r in pool.runs if r.job_id not in ids)
        return allocate(pool.total - pool.spent - fixed, [*map(self._slot, movable), *extra], pool.now)

    def _with_queued(self, pool: Pool, movable: Sequence[CpuRun], new: Sequence[Slot],
                     queued: Sequence[Slot]) -> tuple[dict[str, datetime], bool]:
        """Entitlements as if as many of the queued siblings as fit were running too, so that
        starting them later needs no shortening. The flag says whether ``new`` itself fits."""
        smallest = timedelta(minutes=settings.get(self._store, "min_pod_minutes"))
        room = max(0, int(settings.get(self._store, "max_cpu_pods")) - len(pool.open_runs) - len(new))
        for count in range(min(len(queued), room), -1, -1):
            slots = [*new, *queued[:count]]
            due = self._entitlements(pool, movable, slots)
            at_least = pool.now + smallest
            caps = {s.key: s.cap_at for s in [*map(self._slot, movable), *slots]}
            if all(at >= min(at_least, caps[key] or at_least) for key, at in due.items()):
                return due, True
        return due, False

    # -- moving deadlines ----------------------------------------------------
    def _push(self, run: CpuRun, at: datetime) -> CpuRun:
        """Set the provider's deadline. The ledger never shows an earlier one than may be true."""
        assert run.instance_id is not None and run.stop_at is not None
        later = at > run.stop_at
        self._ledger.update(run.job_id, stop_known=False, **({"stop_at": at} if later else {}))
        held = self._client.set_deadline(run.instance_id, at)
        return self._ledger.update(run.job_id, stop_at=held, stop_known=True, note=None,
                                   span_s=(held - self._clock()).total_seconds())

    def _make_room(self, pool: Pool, movable: Sequence[CpuRun], need_usd: float,
                   floors: dict[str, datetime]) -> str | None:
        """Shorten pods, biggest surplus first, until ``need_usd`` is free. Returns what went wrong."""
        def surplus(run: CpuRun) -> float:
            assert run.stop_at is not None
            return cost(run.rate_per_hr or 0.0, (run.stop_at - floors[run.job_id]).total_seconds())

        for run in sorted((r for r in movable if r.job_id in floors), key=surplus, reverse=True):
            if need_usd <= NEGLIGIBLE_USD:
                return None
            if (take := min(need_usd, surplus(run))) <= NEGLIGIBLE_USD:
                break
            assert run.stop_at is not None and run.rate_per_hr
            target = (run.stop_at - timedelta(hours=take / run.rate_per_hr)).replace(microsecond=0)
            try:
                after = self._push(run, target)
            except PodctlError as e:
                log.warning("could not shorten %s: %s", run.instance_id, e)
                return f"could not shorten pod {run.instance_id}: {e}"
            need_usd -= run.held(pool.now) - after.held(pool.now)
        return None if need_usd <= NEGLIGIBLE_USD else "the other pods can't be shortened enough"

    # -- the two callers -----------------------------------------------------
    def admit(self, holder: Job, slot: Slot, queued: Sequence[Slot]) -> Admission:
        """Make room for a new pod. Every shortening it needs is confirmed when this returns."""
        pool = self.pool(holder)
        if self._waiting(f"admit {holder.id}", pool.now):
            return Admission(reason=self._problems[holder.id])
        movable = [r for r in pool.runs if self._movable(r, pool.now)]
        due, fits = self._with_queued(pool, movable, [slot], queued)
        minutes = (due[slot.key] - pool.now).total_seconds() / 60
        if not fits:
            why = (f"${pool.spent:.2f} of the agent's ${pool.total:.2f} budget is spent and running pods hold "
                   f"${pool.held:.2f}; at ${slot.rate:g}/hr this pod would get {minutes:.0f} min "
                   f"(minimum {settings.get(self._store, 'min_pod_minutes'):g})")
            if pool.open_runs:
                return Admission(reason=f"waiting for a sibling pod to finish: {why}")
            return Admission(reason=f"budget exhausted: {why}", never=True)
        seconds = (due[slot.key] - pool.now).total_seconds()
        short = cost(slot.rate, seconds) - pool.free
        if short > NEGLIGIBLE_USD:
            floors = {r.job_id: min(due[r.job_id], max(pool.now + KEEP_WHEN_SHORTENING,
                                                       pool.now + timedelta(seconds=seconds / 2))) for r in movable}
            if problem := self._make_room(pool, movable, short, floors):
                self._problems[holder.id] = f"waiting: {problem}"
                self._postpone(f"admit {holder.id}", pool.now)
                return Admission(reason=self._problems[holder.id])
        return Admission(seconds=max(1, int(seconds) - LAUNCH_SLACK_S))

    def tend(self, holder: Job, queued: Callable[[], Sequence[Slot]]) -> list[str]:
        """Extend pods about to reach their deadline, and repair the rule if a pod turned out
        to cost more than quoted. Usually finds nothing to do and sends nothing. Returns the
        jobs that must stop now because there is no money left for them."""
        pool = self.pool(holder)
        movable = [r for r in pool.runs if self._movable(r, pool.now)]
        if pool.free < -NEGLIGIBLE_USD:
            if self._waiting(holder.id, pool.now):
                return []
            due = self._entitlements(pool, movable, [])
            broke = [r.job_id for r in movable if due[r.job_id] - pool.now < SMALLEST_EXTENSION]
            rest = [r for r in movable if r.job_id not in broke]
            freed = sum(r.held(pool.now) for r in movable if r.job_id in broke)
            if problem := self._make_room(pool, rest, -pool.free - freed, due):
                log.error("budget of %s is overcommitted by $%.4f: %s", holder.id, -pool.free, problem)
                self._postpone(holder.id, pool.now)
            return broke
        for run in movable:
            if run.stop_known and self._is_near(run, pool.now) and not self._waiting(run.job_id, pool.now):
                self._extend(holder, run.job_id, queued())
        return []

    def _waiting(self, key: str, now: datetime) -> bool:
        return self._retry_at.get(key, now) > now

    def _postpone(self, key: str, now: datetime) -> None:
        self._retry_at[key] = now + RETRY_AFTER

    @staticmethod
    def _is_near(run: CpuRun, now: datetime) -> bool:
        assert run.stop_at is not None
        return run.stop_at - now < max(EXTEND_WHEN_LEFT, timedelta(seconds=(run.span_s or 0) / 4))

    def _extend(self, holder: Job, job_id: str, queued: Sequence[Slot]) -> None:
        pool = self.pool(holder)  # again: an earlier extension changed it
        movable = [r for r in pool.runs if self._movable(r, pool.now)]
        run = next((r for r in movable if r.job_id == job_id), None)
        if run is None or run.stop_at is None:
            return
        due, _ = self._with_queued(pool, movable, [], queued)
        gain = due[job_id] - run.stop_at
        if gain < (SMALLEST_EXTENSION if run.stop_at - pool.now < LAST_CALL else WORTH_EXTENDING):
            return
        rate = run.rate_per_hr or 0.0
        short = cost(rate, gain.total_seconds()) - pool.free
        if short > NEGLIGIBLE_USD:  # its fair share is held by siblings that have more than theirs
            others = [r for r in movable if r.job_id != job_id and r.stop_known]
            self._make_room(pool, others, short, {r.job_id: due[r.job_id] for r in others})
            pool = self.pool(holder)
        target = due[job_id]
        if rate > 0:
            target = min(target, run.stop_at + timedelta(hours=max(0.0, pool.free) / rate))
        if target - run.stop_at < SMALLEST_EXTENSION:
            return
        try:
            self._push(run, target.replace(microsecond=0))
        except PodctlError as e:
            log.warning("could not extend %s: %s", run.instance_id, e)
            self._ledger.update(job_id, note=f"could not extend: {e}")
            self._postpone(job_id, pool.now)


def cap_at(spec: object, started_at: datetime | None) -> datetime | None:
    """When the job's own time limit ends, if it has one."""
    if isinstance(spec, CPUJobSpec) and spec.lifetime is LifetimeMode.TERMINATE_TIME_BOUND \
            and spec.lifetime_bound_s and started_at is not None:
        return started_at + timedelta(seconds=spec.lifetime_bound_s)
    return None


def slot_for(job: Job, rate: float, now: datetime) -> Slot:
    """What a queued job would claim if it started now."""
    return replace(Slot(job.id, rate), cap_at=cap_at(job.spec, now))

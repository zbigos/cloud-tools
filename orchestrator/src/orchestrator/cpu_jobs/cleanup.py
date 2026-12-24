"""The end of a pod: its ledger entry is only closed once the pod is known to be gone."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timedelta

from ..cpu import CPUJobSpec
from ..money.ledger import CpuRun, Ledger
from ..schema import Job, JobStatus, LifetimeMode
from .discover import ExternalPod
from .executor import PodctlExecutor
from .podctl_client import PodctlError
from .run_dir import RunProgress

log = logging.getLogger(__name__)

RETRY_DESTROY = timedelta(seconds=30)
CREATE_SETTLES = timedelta(seconds=45)  # a create call podctl didn't survive may still go through


class PodCleanup:
    """Destroys what podctl left behind, and keeps trying until that is confirmed."""

    def __init__(self, ledger: Ledger, executor: PodctlExecutor, *, listing: Callable[[], list[ExternalPod]],
                 clock: Callable[[], datetime]) -> None:
        self._ledger = ledger
        self._executor = executor
        self._listing = listing  # what podctl ls says this tick; raises PodctlError
        self._clock = clock
        self._retry_at: dict[str, datetime] = {}

    def confirm_gone(self, job: Job, run: CpuRun, progress: RunProgress) -> None:
        """Close the ledger entry once the pod is known to be gone, destroying it if need be.
        Until then the entry stays open and keeps counting, and the next tick tries again."""
        now = self._clock()
        assert isinstance(job.spec, CPUJobSpec)
        if progress.destroyed_at is not None or progress.never_created and run.instance_id is None:
            self._ledger.close(run, progress.destroyed_at or run.started_at or now)
            return
        kept = job.spec.lifetime is LifetimeMode.NO_TERMINATE and progress.finished_rc is not None
        if kept and progress.instance_id and job.status is not JobStatus.CANCELLED:
            self._ledger.close(run, now, note=f"pod {progress.instance_id} was kept running, as asked")
            return
        if self._retry_at.get(job.id, now) > now:
            return
        try:
            pod = next((p for p in self._listing() if p.instance_id == run.instance_id or p.name == run.pod_name), None)
            if pod is not None:
                self._executor.client.destroy(pod.instance_id)
        except PodctlError as e:
            log.error("the pod of job %s may still be billing: %s", job.id, e)
            self._ledger.update(job.id, note=f"its pod may still be billing: {e}")
            self._retry_at[job.id] = now + RETRY_DESTROY
            return
        if pod is not None:
            self._ledger.close(run, now, note="its pod was destroyed by the scheduler")
        elif run.instance_id is not None or now >= (progress.creating_at or now) + CREATE_SETTLES:
            self._ledger.close(run, min(now, run.stop_at or now))

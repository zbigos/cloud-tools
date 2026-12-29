"""What a new daemon does about the jobs an earlier one left behind.

Most of it is the normal per-tick work: ``CpuJobs.follow`` goes by the ledger and the run
directories, not by memory, so it settles, reattaches, cleans up or queues again whatever
it finds. This module handles what has no ledger entry, and counts for the startup message.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime

from .files import discard_files
from .follow import CpuJobs, Transition
from ..money.ledger import Ledger, RunState
from ..schema import JobKind, JobStatus
from ..store import JobStore

log = logging.getLogger(__name__)

ACTIVE = (JobStatus.ALLOCATING, JobStatus.PROVISIONING, JobStatus.SETUP, JobStatus.RUNNING,
          JobStatus.COLLECTING, JobStatus.DESTROYING)


def count_running(ledger: Ledger, jobs: CpuJobs) -> int:
    """CPU jobs whose podctl is still at work."""
    return sum(jobs.processes.run_dir(run.job_id).is_running() for run in ledger.open_runs())


def settle_untracked(store: JobStore, ledger: Ledger, *, transition: Transition,
                     clock: Callable[[], datetime]) -> None:
    """Fail CPU jobs that look active although nothing is on record as running them.

    Daemons from before the ledger ran podctl as a child without leaving a trace. Their
    jobs can't be followed, but a pod they left is put on the ledger and then destroyed."""
    open_runs = {run.job_id for run in ledger.open_runs()}
    for status in ACTIVE:
        for job in store.list_jobs(kind=JobKind.CPU, status=status):
            if job.id in open_runs:
                continue
            log.warning("CPU job %s was %s, but no run is on record; failing it", job.id, status.value)
            if job.instance_id:
                ledger.ensure(job.id, None)
                ledger.update(job.id, state=RunState.CLOSING, instance_id=job.instance_id,
                              started_at=job.started_at or clock())
            discard_files(transition(job.id, JobStatus.FAILED,
                                     error="the daemon that ran this job stopped and left no record of it"))

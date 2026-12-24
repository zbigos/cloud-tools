"""Follows CPU jobs from launch to a pod that is confirmed gone.

``CpuJobs.follow`` runs every tick and works only from what is on disk (ledger, run
directory), so it doesn't matter whether this daemon or an earlier one started the job.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Protocol

from ..cpu import CPUJobSpec
from .files import collect_results, discard_files
from .discover import ExternalPod
from .executor import PodctlExecutor, build_run_argv
from ..money.ledger import CpuRun, Ledger, RunState
from .podctl_client import PodctlError
from .run_dir import RunDir, RunProgress
from ..schema import Job, JobStatus, LifetimeMode
from ..store import InvalidTransitionError, JobStore

log = logging.getLogger(__name__)

KILL_AFTER = timedelta(seconds=30)      # podctl's time to destroy its pod after a cancel
RETRY_DESTROY = timedelta(seconds=30)
CREATE_SETTLES = timedelta(seconds=45)  # a create call podctl didn't survive may still go through
PHASES = {"creating": JobStatus.ALLOCATING, "created": JobStatus.PROVISIONING, "running": JobStatus.RUNNING,
          "downloading": JobStatus.COLLECTING, "destroying": JobStatus.DESTROYING}


class Transition(Protocol):
    def __call__(self, job_id: str, status: JobStatus, *, error: str | None = None,
                 exit_code: int | None = None) -> Job: ...


class CpuJobs:
    def __init__(self, store: JobStore, ledger: Ledger, executor: PodctlExecutor, *, transition: Transition,
                 notify_progress: Callable[[str, float], object], listing: Callable[[], list[ExternalPod]],
                 clock: Callable[[], datetime]) -> None:
        self._store = store
        self._ledger = ledger
        self._executor = executor
        self._transition = transition
        self._notify_progress = notify_progress
        self._listing = listing  # what podctl ls says this tick; raises PodctlError
        self._clock = clock
        self._runs_dir = executor.runs_dir or Path(store.path).parent / "runs"
        self._dirs: dict[str, RunDir] = {}
        self._processes: dict[str, subprocess.Popen[bytes]] = {}
        self._signalled: set[str] = set()
        self._retry_at: dict[str, datetime] = {}

    def run_dir(self, job_id: str) -> RunDir:
        return self._dirs.setdefault(job_id, RunDir(self._runs_dir, job_id))

    # -- launch --------------------------------------------------------------
    def launch(self, job: Job, run: CpuRun, *, rate: float | None, seconds: int) -> bool:
        """Start podctl for a queued job. Each step is on record before the next one, so a
        crash anywhere in between is picked up by :meth:`follow`."""
        assert isinstance(job.spec, CPUJobSpec)
        now = self._clock()
        endless = job.spec.lifetime is LifetimeMode.NO_TERMINATE
        run = self._ledger.update(
            job.id, state=RunState.LIVE, attempts=run.attempts + 1, rate_per_hr=rate, instance_id=None,
            started_at=now, ended_at=None, stop_at=None if endless else now + timedelta(seconds=seconds),
            stop_known=True, span_s=None if endless else seconds, not_before=None, note=None)
        try:
            self._transition(job.id, JobStatus.ALLOCATING)
        except InvalidTransitionError:  # cancelled a moment ago
            self._ledger.set_aside(run, run.started_at or now, started_at=None)
            return False
        directory = self.run_dir(job.id)
        self._signalled.discard(job.id)
        argv = build_run_argv(job.spec, podctl_bin=self._executor.podctl_bin, base_dir=self._executor.base_dir,
                              max_runtime_s=seconds, pod_name=run.pod_name, events=directory.path / "events.jsonl")
        try:
            self._processes[job.id] = directory.start(argv, pod_name=run.pod_name, attempt=run.attempts)
        except OSError as e:
            self._fail(job, f"can't start podctl: {e}")
            self._ledger.update(job.id, state=RunState.CLOSING)
            return False
        return True

    # -- every tick ----------------------------------------------------------
    def follow(self, run: CpuRun) -> RunProgress | None:
        """Bring one open run up to date. Returns its progress if it failed for lack of
        capacity without leaving a pod, so that the caller can queue it again."""
        job = self._store.get_job(run.job_id)
        directory = self.run_dir(run.job_id)
        alive = directory.is_running()  # before reading: a dead podctl writes nothing more
        progress = directory.progress(run.attempts)
        self._reap(run.job_id, progress.pid)
        run = self._learn(run, progress)
        if run.state is RunState.CLOSING or job.is_terminal:
            if alive and progress.finished_rc is None:  # cancelled, and podctl hasn't cleaned up yet
                self.stop(job, progress)
            elif not alive:  # podctl no longer needs the job's files
                discard_files(job)
                self._confirm_gone(job, self._ledger.update(run.job_id, state=RunState.CLOSING), progress)
        elif progress.finished_rc is not None:
            if progress.error_kind in ("capacity", "provider") and progress.never_created:
                return progress
            self._advance(job, progress)
            self._settle(job, run, progress)
        elif alive:
            self._advance(job, progress)
            percent = directory.percent()
            if percent is not None and percent != job.progress_pct:
                self._notify_progress(job.id, percent)
            if not run.stop_known:
                self._look_up_deadline(run)
        else:
            return self._died(job, run, progress)
        return None

    def _learn(self, run: CpuRun, progress: RunProgress) -> CpuRun:
        """Replace what was assumed at launch by what podctl reports."""
        if progress.instance_id is None or run.instance_id is not None:
            return run
        changes: dict[str, object] = {"instance_id": progress.instance_id, "failures": 0,
                                      "started_at": progress.creating_at or run.started_at}
        if progress.rate_per_hr is not None:
            changes["rate_per_hr"] = progress.rate_per_hr
        if progress.stop_at is not None:
            changes["stop_at"] = progress.stop_at
        elif run.span_s is not None and progress.created_at is not None:
            changes["stop_at"] = progress.created_at + timedelta(seconds=run.span_s)
        spec = self._store.get_job(run.job_id).spec
        self._store.attach_instance(run.job_id, progress.instance_id, provider="runpod",
                                    shape=spec.shape if isinstance(spec, CPUJobSpec) else None)
        return self._ledger.update(run.job_id, **changes)

    def _look_up_deadline(self, run: CpuRun) -> None:
        """A deadline change failed or was cut short: see what the provider really has."""
        try:
            pod = next((p for p in self._listing() if p.instance_id == run.instance_id), None)
        except PodctlError as e:
            log.warning("can't check the deadline of pod %s: %s", run.instance_id, e)
            return
        if pod is not None:
            self._ledger.update(run.job_id, stop_at=pod.stop_at or run.stop_at, stop_known=True)

    def _advance(self, job: Job, progress: RunProgress) -> None:
        """Move the job through the phases podctl went through."""
        order = list(PHASES.values())
        status = job.status
        for phase in progress.phases:
            target = PHASES.get(phase)
            if target is None or status in order and order.index(target) <= order.index(status):
                continue
            try:
                status = self._transition(job.id, target).status
            except InvalidTransitionError:  # a shortcut like allocating -> destroying, or just cancelled
                continue

    def _settle(self, job: Job, run: CpuRun, progress: RunProgress) -> None:
        rc = progress.finished_rc or 0
        if progress.exit_rc == 0 and progress.destroy_error is not None:
            rc = 0  # the job itself went fine; the pod it left behind is the ledger's business
        try:
            collect_results(job, rc)
        except Exception as e:
            self._fail(job, str(e), exit_code=rc)
        else:
            if rc == 0:
                self._try_transition(job, JobStatus.SUCCEEDED)
            else:
                error = progress.error or f"podctl run exited {rc}"
                if run.stop_at is not None and self._clock() >= run.stop_at:
                    error = f"the pod was stopped at its deadline, {run.stop_at:%Y-%m-%d %H:%M} UTC: {error}"
                self._fail(job, error, exit_code=rc)
        self._ledger.update(job.id, state=RunState.CLOSING)  # its pod and files are dealt with once podctl is gone

    def _died(self, job: Job, run: CpuRun, progress: RunProgress) -> RunProgress | None:
        """podctl is gone without saying how it ended."""
        if progress.never_created:
            tail = self.run_dir(job.id).output_tail()
            if progress.pid is None and not tail:  # it never ran at all: nothing lost, try again
                return RunProgress(error_kind="lost", error="podctl never started")
            self._fail(job, f"podctl stopped before creating a pod: {tail or 'no output'}")
            self._ledger.update(job.id, state=RunState.CLOSING)
            return None
        try:
            self._listing()
        except PodctlError as e:
            log.warning("podctl died while running job %s, and podctl ls fails: %s", job.id, e)
            return None  # we can't tell what is left of it: change nothing, look again next tick
        self._fail(job, "podctl died without finishing the job; its results are lost")
        discard_files(job)
        self._confirm_gone(job, self._ledger.update(job.id, state=RunState.CLOSING), progress)
        return None

    # -- the end of a pod ----------------------------------------------------
    def _confirm_gone(self, job: Job, run: CpuRun, progress: RunProgress) -> None:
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

    def stop(self, job: Job, progress: RunProgress | None = None) -> None:
        """Ask podctl to destroy its pod and quit; kill it if it is still there after a while."""
        directory = self.run_dir(job.id)
        run = self._ledger.get(job.id)
        if run is None or not directory.is_running():
            return
        process = self._processes.get(job.id)
        pid = process.pid if process else (progress or directory.progress(run.attempts)).pid
        if pid is None:
            return  # it hasn't written its first event yet; the next tick gets it
        overdue = job.finished_at is not None and self._clock() - job.finished_at > KILL_AFTER
        if overdue or job.id not in self._signalled:
            self._signalled.add(job.id)
            try:
                os.killpg(pid, signal.SIGKILL if overdue else signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass

    # -- small things --------------------------------------------------------
    def _try_transition(self, job: Job, status: JobStatus, *, error: str | None = None,
                        exit_code: int | None = None) -> None:
        try:
            self._transition(job.id, status, error=error, exit_code=exit_code)
        except InvalidTransitionError:
            log.info("job %s was settled meanwhile; not marking it %s", job.id, status.value)

    def _fail(self, job: Job, error: str, exit_code: int | None = None) -> None:
        self._try_transition(job, JobStatus.FAILED, error=error, exit_code=exit_code)

    def _reap(self, job_id: str, pid: int | None) -> None:
        """Collect podctl's exit status, or it stays around as a zombie."""
        process = self._processes.get(job_id)
        if process is not None:
            if process.poll() is not None:
                del self._processes[job_id]
        elif pid is not None:  # ours as well if this daemon re-executed itself since
            try:
                os.waitpid(pid, os.WNOHANG)
            except (ChildProcessError, OverflowError):
                pass

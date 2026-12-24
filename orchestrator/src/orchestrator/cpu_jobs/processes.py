"""The ``podctl run`` processes: started, signalled and reaped here, but never waited for."""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path

from ..money.ledger import Ledger
from ..schema import Job
from .run_dir import RunDir, RunProgress

KILL_AFTER = timedelta(seconds=30)      # podctl's time to destroy its pod after a cancel


class PodctlProcesses:
    """Only a convenience on top of the run directories: a process that an earlier daemon
    started is not in here, and is signalled by the pid it wrote down."""

    def __init__(self, runs_dir: Path, ledger: Ledger, clock: Callable[[], datetime]) -> None:
        self._runs_dir = runs_dir
        self._ledger = ledger
        self._clock = clock
        self._dirs: dict[str, RunDir] = {}
        self._processes: dict[str, subprocess.Popen[bytes]] = {}
        self._signalled: set[str] = set()

    def run_dir(self, job_id: str) -> RunDir:
        """The job's run directory. It may not exist yet."""
        return self._dirs.setdefault(job_id, RunDir(self._runs_dir, job_id))

    def start(self, job_id: str, argv: Sequence[str], *, pod_name: str, attempt: int) -> None:
        """Start podctl for an attempt at a job. Raises ``OSError`` if that fails."""
        self._signalled.discard(job_id)
        self._processes[job_id] = self.run_dir(job_id).start(argv, pod_name=pod_name, attempt=attempt)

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

    def reap(self, job_id: str, pid: int | None) -> None:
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

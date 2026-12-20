"""Real CPU-job execution via ``podctl run`` (subprocess).

The orchestrator stays standalone: it shells out to the ``podctl`` binary
instead of importing it. ``podctl run`` is a one-shot
create -> upload -> exec -> download -> destroy, which maps onto a
:class:`~orchestrator.cpu.CPUJobSpec` almost directly. Phases happen
inside ``podctl run``; the executor reports them to the caller via
``on_phase`` so the scheduler can transition the job and notify
subscribers as it goes. A non-zero exit code means the job failed.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from .cpu import CPUJobSpec
from .schema import LifetimeMode

Phase = Callable[[str], None]


class RunHandle:
    """A live ``podctl run`` invocation, so a cancel can abort the real work.

    Marking a job cancelled in the DB is not enough: the local ``podctl
    run`` and the remote pod keep going (and billing) until they finish.
    :meth:`abort` destroys the pod and stops the local process.
    """

    def __init__(self, executor: PodctlExecutor) -> None:
        self._executor = executor
        self.instance_id: str | None = None
        self._proc: subprocess.Popen | None = None

    def abort(self) -> None:
        """Destroy the pod and stop the local ``podctl run``. Best effort."""
        if self.instance_id:
            try:
                subprocess.run([self._executor.podctl_bin, "destroy", self.instance_id, "-y"],
                               capture_output=True, text=True, timeout=120)
            except Exception:
                pass  # podctl run's own finally will retry the destroy
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass


def build_run_argv(spec: CPUJobSpec, *, podctl_bin: str = "podctl",
                   base_dir: Path | None = None, default_max_runtime_s: int = 1800) -> list[str]:
    """Translate a CPUJobSpec into a ``podctl run`` command line."""
    base = Path(base_dir) if base_dir else Path.cwd()
    argv = [podctl_bin, "run", "--shape", spec.shape, "--image", spec.image,
            "--disk", str(spec.disk_gb)]
    if spec.spot:
        argv.append("--spot")
    if spec.region:
        argv += ["--region", spec.region]
    for volume in spec.volumes:
        argv += ["--volume", volume]
    bound = spec.lifetime_bound_s if spec.lifetime is LifetimeMode.TERMINATE_TIME_BOUND else None
    argv += ["--max-runtime", _duration(bound or default_max_runtime_s)]
    if spec.upload:
        argv += ["--upload", str((base / spec.upload) if not Path(spec.upload).is_absolute()
                                 else spec.upload)]
    for download in spec.downloads:
        local = (base / download.local) if not Path(download.local).is_absolute() else Path(download.local)
        argv += ["--download", download.remote, str(local)]
    argv.append("-y")
    argv.append("--")
    argv.append(" && ".join([*spec.setup_commands, spec.command]))
    return argv


def _duration(seconds: int) -> str:
    if seconds >= 3600 and seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    return f"{seconds // 60}m" if seconds % 60 == 0 else f"{seconds}s"


class PodctlExecutor:
    """Runs CPU jobs with ``podctl run``; one call per job."""

    def __init__(self, *, podctl_bin: str = "podctl", base_dir: Path | None = None,
                 default_max_runtime_s: int = 1800) -> None:
        self.podctl_bin = podctl_bin
        self.base_dir = Path(base_dir) if base_dir else None
        self.default_max_runtime_s = default_max_runtime_s

    def execute(self, spec: CPUJobSpec, *, on_phase: Phase = lambda phase: None,
                on_instance: Callable[[str], None] | None = None,
                on_progress: Callable[[int], None] | None = None,
                on_started: Callable[[RunHandle], None] | None = None,
                max_attempts: int = 4) -> int:
        """Run ``spec`` to completion, reporting phases live. Returns the exit code.

        ``podctl run`` streams its progress: it prints ``created <id>``
        as soon as the instance exists, then forwards the remote command's
        stdout. Reading it line-by-line (instead of blocking on the whole
        run) lets the caller move the job through ``allocating`` →
        ``provisioning`` → ``running`` as those actually happen, attach
        the instance id while the job is running, and parse ``PROGRESS``
        lines from the workload itself.

        A capacity rejection at creation (``no longer any instances
        available``) is retried with backoff: cheapest shapes sell out
        transiently, and four pods asked for at once can hit it. The job
        stays ``allocating`` across retries — no instance exists yet.
        """
        argv = build_run_argv(spec, podctl_bin=self.podctl_bin, base_dir=self.base_dir,
                              default_max_runtime_s=self.default_max_runtime_s)
        seen: set[str] = set()

        def fire(phase: str) -> None:
            if phase not in seen:
                seen.add(phase)
                on_phase(phase)

        handle = RunHandle(self)
        if on_started:
            on_started(handle)  # register before the first attempt, so a cancel can abort it
        for attempt in range(1, max_attempts + 1):
            fire("allocating")  # seen-guarded: capacity retries stay allocating
            output: list[str] = []
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    start_new_session=True)
            handle._proc = proc
            for line in proc.stdout:  # type: ignore[union-attr]
                print(line, file=sys.stderr, end="")
                output.append(line)
                if m := re.match(r"created (\S+)", line):
                    handle.instance_id = m.group(1)
                    if on_instance:
                        on_instance(m.group(1))
                    fire("provisioning")  # instance exists; still booting / uploading
                elif line.startswith("  $ "):
                    fire("running")  # podctl is about to exec the command
                elif m := re.match(r"PROGRESS (\d+)", line):
                    if on_progress:
                        on_progress(int(m.group(1)))
                elif "downloading" in line:
                    fire("collecting")
                elif "destroyed" in line:
                    fire("destroying")
            rc = proc.wait()
            combined = "".join(output)
            if rc != 0 and "no longer any instances available" in combined \
                    and attempt < max_attempts:
                time.sleep(30 * attempt)
                continue
            if "provisioning" in seen:
                # The command did run even if we missed its marker line;
                # keep the phase order legal before the tail phases.
                fire("running")
                # podctl run downloads before it destroys; mirror that order.
                fire("collecting")
                fire("destroying")
            return rc
        return rc  # unreachable: the loop always returns

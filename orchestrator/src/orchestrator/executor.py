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

import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from .cpu import CPUJobSpec
from .schema import LifetimeMode

Phase = Callable[[str], None]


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
                max_attempts: int = 4) -> int:
        """Run ``spec`` to completion, reporting phases. Returns the exit code.

        A capacity rejection at creation (``no longer any instances
        available``) is retried with backoff: cheapest shapes sell out
        transiently, and four pods asked for at once can hit it.
        """
        argv = build_run_argv(spec, podctl_bin=self.podctl_bin, base_dir=self.base_dir,
                              default_max_runtime_s=self.default_max_runtime_s)
        for attempt in range(1, max_attempts + 1):
            on_phase("provisioning")
            proc = subprocess.run(argv, capture_output=True, text=True)
            print(proc.stdout, file=sys.stderr, end="")
            print(proc.stderr, file=sys.stderr, end="")
            created = re.search(r"^created (\S+)", proc.stderr, re.M)
            if created:  # an instance existed, so the job did run
                if on_instance:
                    on_instance(created.group(1))
                on_phase("running")
                # podctl run downloads before it destroys; mirror that order here.
                on_phase("collecting")
                on_phase("destroying")
            if proc.returncode == 0:
                return 0
            if "no longer any instances available" in proc.stderr and attempt < max_attempts:
                time.sleep(30 * attempt)
                continue
            return proc.returncode
        return proc.returncode

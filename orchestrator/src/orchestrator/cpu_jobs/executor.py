"""How CPU jobs are run: the ``podctl run`` command line, and where runs are kept.

The orchestrator stays standalone: it runs the ``podctl`` command instead of importing it.
``podctl run`` is create -> upload -> exec -> download -> destroy, which maps onto a
:class:`~orchestrator.cpu.CPUJobSpec` almost directly. ``runs.py`` starts and follows it,
``cpu_jobs.py`` turns what it reports into job states.
"""

from __future__ import annotations

from pathlib import Path

from ..cpu import CPUJobSpec
from .podctl_client import PodctlClient
from ..schema import LifetimeMode

DEFAULT_MAX_RUNTIME_S = 1800


def build_run_argv(spec: CPUJobSpec, *, podctl_bin: str = "podctl", base_dir: Path | None = None,
                   max_runtime_s: int = DEFAULT_MAX_RUNTIME_S, pod_name: str | None = None,
                   events: Path | None = None) -> list[str]:
    """Translate a CPUJobSpec into a ``podctl run`` command line."""
    base = Path(base_dir) if base_dir else Path.cwd()  # joining an absolute path ignores the base
    argv = [podctl_bin, "run", "--shape", spec.shape, "--image", spec.image, "--disk", str(spec.disk_gb)]
    if pod_name:
        argv += ["--name", pod_name]
    if events:
        argv += ["--events", str(events)]
    if spec.spot:
        argv.append("--spot")
    if spec.region:
        argv += ["--region", spec.region]
    for volume in spec.volumes:
        argv += ["--volume", volume]
    for key, value in spec.env.items():
        argv += ["--env", f"{key}={value}"]
    if spec.lifetime is LifetimeMode.NO_TERMINATE:
        argv += ["--keep", "--max-runtime", "0"]
    else:
        argv += ["--max-runtime", f"{max_runtime_s}s"]
    if spec.upload:
        argv += ["--upload", str(base / spec.upload)]
    for download in spec.downloads:
        argv += ["--download", download.remote, str(base / download.local)]
    return [*argv, "-y", "--", " && ".join([*spec.setup_commands, spec.command])]


class PodctlExecutor:
    """Settings for running CPU jobs. Without one, the daemon leaves them queued."""

    def __init__(self, *, podctl_bin: str = "podctl", base_dir: Path | None = None,
                 default_max_runtime_s: int = DEFAULT_MAX_RUNTIME_S, runs_dir: Path | None = None,
                 client: PodctlClient | None = None) -> None:
        self.podctl_bin = podctl_bin
        self.base_dir = Path(base_dir) if base_dir else None
        self.default_max_runtime_s = default_max_runtime_s
        self.runs_dir = runs_dir  # None: `runs/` next to the database
        self.client = client or PodctlClient(podctl_bin)

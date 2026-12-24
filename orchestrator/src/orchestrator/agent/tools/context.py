"""What a tool gets to work with, besides the arguments the agent chose."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ...notifications import Router
from ...schema import Job
from ...store import JobStore
from ..sandbox import Sandbox


@dataclass
class StageContext:
    """Host-side inputs a ``prepare`` hook stages for one job's run.

    Structured tools (``crop``, ``validate``, ``make_view``) run the
    canonical toolkit scripts host-side -- never through the agent's
    shell -- so they need host paths, not guest binds. ``ro_binds``
    are still passed to the sandbox factory for any job that wants
    read-only mounts.
    """

    ro_binds: list[tuple[Path | str, str]] = field(default_factory=list)
    toolkit: Path | None = None   # host dir with crop.py / validate.py / ...
    scan: Path | None = None      # host path to the original scan (crop)
    stem: str | None = None       # page stem, for default crop out-dir


@dataclass(frozen=True)
class ToolContext:
    """What one tool call may use. The runtime fills it in; nothing here comes from the call itself."""

    store: JobStore
    job: Job
    sandbox: Sandbox
    stage: StageContext
    router: Router
    notify_progress: Callable[[str, float], Job]  # job id, percent
    exec_timeout_s: float         # for an ``exec`` that names no timeout
    python: str                   # the interpreter for toolkit scripts
    known_tools: tuple[str, ...]  # every tool there is, for a job without ``allowed_tools``

    @property
    def workspace(self) -> Path:
        """The agent's folder on the host. The agent sees it as ``/workspace``."""
        return self.sandbox.workspace

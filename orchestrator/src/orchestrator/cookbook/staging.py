"""Stage cookbook inputs into an agent's workspace before its run.

The driver records everything a stage needs in the job's
``MLContext.state`` under the ``cookbook`` key (persisted with the job
definition, so the hook works however the job was queued). The
``AgentRuntime.prepare`` hook :func:`prepare_hook` then, once per run:

- copies the prep outputs for the page into ``<workspace>/work/<stem>/``
  (the prompts' ``{work_dir}``),
- copies stage inputs (transcription, resolved JSON, sidecars) into
  ``<workspace>/out/``,
- returns a :class:`~orchestrator.agent.StageContext` carrying host
  paths for the structured tools (``crop`` / ``validate`` /
  ``make_view`` run the vendored toolkit host-side; the agent never
  sees a shell). The scan is deliberately *not* mounted: only the
  ``crop`` tool may read it.

Jobs without cookbook state are untouched (the hook returns ``[]``).
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..agent import StageContext
from ..schema import Job

STATE_KEY = "cookbook"

TOOLKIT_DIR = Path(__file__).parent / "toolkit"


def toolkit_dir() -> Path:
    """Vendored toolkit directory (prep/crop/validate/build scripts)."""
    return TOOLKIT_DIR


def stage_state(*, stage: str, stem: str, scan: str | Path,
                work_dir: str | Path | None = None,
                inputs: Mapping[str, str | Path] | None = None,
                prompts: str = "a", fingerprint: str | None = None) -> dict[str, Any]:
    """The ``MLContext.state['cookbook']`` dict for one stage job.

    ``inputs`` maps a workspace-relative destination (e.g.
    ``out/<stem>.json``) to a host path to copy in. ``prompts`` is the
    prompt variant and ``fingerprint`` identifies everything that went into
    the job, so the driver can tell when a finished one may be reused.
    """
    return {
        "stage": stage,
        "stem": stem,
        "scan": str(scan),
        "work_dir": str(work_dir) if work_dir else None,
        "inputs": {dest: str(src) for dest, src in (inputs or {}).items()},
        "prompts": prompts,
        "fingerprint": fingerprint,
    }


def prepare_hook(job: Job, workspace: Path) -> StageContext | None:
    """``AgentRuntime.prepare`` hook: stage cookbook inputs, return tool context."""
    state = getattr(job.spec, "context", None)
    cookbook = (state.state or {}).get(STATE_KEY) if state is not None else None
    if not isinstance(cookbook, dict) or not cookbook.get("stem"):
        return None
    workspace.mkdir(parents=True, exist_ok=True)
    stem = cookbook["stem"]
    if cookbook.get("work_dir"):
        _copy_tree(Path(cookbook["work_dir"]), workspace / "work" / stem)
    for dest, src in (cookbook.get("inputs") or {}).items():
        target = workspace / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    return StageContext(toolkit=TOOLKIT_DIR, scan=Path(cookbook["scan"]),
                        stem=stem)


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.is_dir():
        raise FileNotFoundError(f"cookbook staging source missing: {src}")
    shutil.copytree(src, dst, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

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

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..agent.tools.context import StageContext
from ..paths import is_plain_name, resolve_inside, safe_copy_tree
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
    """``AgentRuntime.prepare`` hook: stage cookbook inputs, return tool context.

    Sources are host paths and are trusted: only the driver may write this
    state (see ``agent_spawn.ML_SPEC_KEYS``). Destinations are checked anyway.
    """
    state = getattr(job.spec, "context", None)
    cookbook = (state.state or {}).get(STATE_KEY) if state is not None else None
    if not isinstance(cookbook, dict) or not cookbook.get("stem"):
        return None
    workspace.mkdir(parents=True, exist_ok=True)
    stem = cookbook["stem"]
    if not isinstance(stem, str) or not is_plain_name(stem):
        raise ValueError(f"cookbook stem must be a plain name, got {stem!r}")
    copies = dict(cookbook.get("inputs") or {})
    # Check every destination before writing anything.
    for dest in (f"work/{stem}", *copies):
        resolve_inside(workspace, dest)
    if cookbook.get("work_dir"):
        work_dir = Path(cookbook["work_dir"]).resolve()
        if not work_dir.is_dir():
            raise FileNotFoundError(f"cookbook staging source missing: {work_dir}")
        safe_copy_tree(work_dir, workspace, f"work/{stem}", skip=("*__pycache__", "*.pyc"))
    for dest, src in copies.items():
        safe_copy_tree(Path(src).resolve(), workspace, dest)
    return StageContext(toolkit=TOOLKIT_DIR, scan=Path(cookbook["scan"]),
                        stem=stem)

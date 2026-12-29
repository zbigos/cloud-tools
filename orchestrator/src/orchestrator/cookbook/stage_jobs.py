"""One pipeline stage as one ML job: create or reuse it, wait, collect files."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from ..agent import build_system_prompt
from ..ml import MLContext, MLJobSpec
from ..paths import resolve_inside
from ..schema import Job, JobStatus, TERMINAL_STATUSES
from .config import DriverConfig, StageFailed
from .staging import STATE_KEY, stage_state


def file_sha256(path: Path) -> str | None:
    """Hex digest of a file, or None if there is no such file."""
    if not path.is_file():
        return None
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def fingerprint(spec: MLJobSpec, *, scan: Path, work_dir: Path | None,
                inputs: dict[str, Path]) -> str:
    """Digest of everything that decides what a stage job will do.

    Two pages may share a file name, and two variants share a page, so a
    finished job is only reused when all of this is the same.
    """
    parts = {
        "scan": file_sha256(scan),
        "geometry": file_sha256(work_dir / "meta.json") if work_dir else None,
        "inputs": {dest: file_sha256(src) for dest, src in inputs.items()},
        "prompt": spec.prompt,
        "system": build_system_prompt(spec.allowed_tools or None,
                                      spec.max_trajectory_attachments, spec.prompt_variant),
        "model": spec.model,
        "variant": spec.prompt_variant,
        "max_turns": spec.max_turns,
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def job_fingerprint(job: Job) -> str | None:
    """The fingerprint a job was created with; None for jobs from before it existed."""
    if not isinstance(job.spec, MLJobSpec):
        return None
    state = job.spec.context.state.get(STATE_KEY)
    return state.get("fingerprint") if isinstance(state, dict) else None


def stage_job(cfg: DriverConfig, *, stage: str, stem: str, scan: Path,
              prompt: str, allowed_tools: tuple[str, ...],
              parent_job_id: str | None = None,
              work_dir: Path | None = None,
              extra_inputs: dict[str, Path] | None = None,
              max_turns: int | None = None,
              max_trajectory_attachments: int | None = None) -> Job:
    """Reuse the job of an earlier run of this exact stage, else create one.

    A matching job (see :func:`fingerprint`) that is queued, running or
    succeeded is waited on as-is, which is what makes a driver restart safe.
    A failed or cancelled one is replaced with a fresh attempt.
    """
    # Resolve to absolute: the daemon's CWD differs from the driver's,
    # and the prepare hook reads these paths from the daemon side.
    scan = scan.resolve()
    work_dir = work_dir.resolve() if work_dir else None
    inputs = {name: (cfg.toolkit / name).resolve() for name in ("vocabulary.md", "schema.json")}
    inputs.update({dest: src.resolve() for dest, src in (extra_inputs or {}).items()})

    def spec(context: MLContext) -> MLJobSpec:
        return MLJobSpec(prompt=prompt, model=cfg.model, allowed_tools=allowed_tools,
                         max_turns=max_turns, prompt_variant=cfg.prompts,
                         max_trajectory_attachments=max_trajectory_attachments,
                         context=context)

    digest = fingerprint(spec(MLContext()), scan=scan, work_dir=work_dir, inputs=inputs)
    same = [j for j in cfg.store.list_jobs() if job_fingerprint(j) == digest]
    if same and not cfg.fresh and same[-1].status not in (JobStatus.FAILED, JobStatus.CANCELLED):
        return same[-1]
    state = stage_state(stage=stage, stem=stem, scan=scan, work_dir=work_dir, inputs=inputs,
                        prompts=cfg.prompts, fingerprint=digest)
    suffix = "" if cfg.prompts == "a" else f"-{cfg.prompts}"
    return cfg.store.create_job(spec(MLContext(state={STATE_KEY: state})), owner_id=cfg.owner_id,
                                parent_job_id=parent_job_id, name=f"{stem}-{stage}{suffix}")


def wait(cfg: DriverConfig, job_id: str) -> Job:
    """Poll until the daemon has finished the job, however it ended."""
    if cfg.waiter is not None:
        return cfg.waiter(cfg.store, job_id)
    while True:
        job = cfg.store.get_job(job_id)
        if job.status in TERMINAL_STATUSES:
            return job
        time.sleep(cfg.poll_s)


def workspace(cfg: DriverConfig, job_id: str) -> Path:
    """Where the job's agent works, on the host."""
    return cfg.agents_root / job_id / "workspace"


def collect(cfg: DriverConfig, job_id: str, rel: str, dest: Path) -> Path:
    """Copy one file out of a job's workspace. Raises ``StageFailed`` if the agent didn't write it."""
    src = resolve_inside(workspace(cfg, job_id), rel)  # never a symlink out of it
    if not src.is_file():
        raise StageFailed(
            f"stage job {job_id} did not produce {rel} (workspace: {src.parent})")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest


def collect_any(cfg: DriverConfig, job_id: str, rels: list[str], dest: Path) -> Path:
    """Like :func:`collect`, for the first of several names that exists."""
    for rel in rels:
        if (workspace(cfg, job_id) / rel).is_file():
            return collect(cfg, job_id, rel, dest)
    raise StageFailed(
        f"stage job {job_id} produced none of {rels} "
        f"(workspace: {workspace(cfg, job_id)})")


def run_stage(cfg: DriverConfig, job: Job) -> Job:
    """Wait for a stage's job. Raises ``StageFailed`` unless it succeeded."""
    done = wait(cfg, job.id)
    if done.status is not JobStatus.SUCCEEDED:
        raise StageFailed(
            f"stage {job.name} ({job.id}) ended {done.status.value}"
            + (f": {done.error}" if done.error else ""))
    return done

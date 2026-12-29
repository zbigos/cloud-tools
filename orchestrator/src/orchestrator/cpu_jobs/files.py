"""Files of the CPU jobs an agent spawns.

The agent names paths in its workspace, but a CPU job starts minutes later,
while the agent is still running commands there. So the executor never touches
the workspace. Everything passes through directories the sandbox cannot see::

    <agents root>/<agent job>/workspace/                     the agent's files
    <agents root>/<agent job>/outgoing/<cpu job>/            upload, copied at spawn
    <agents root>/<agent job>/incoming/<cpu job>/<n>/<local> download number n

``n`` keeps downloads apart: a pod must not be able to plant a symlink in one
download that the next one is written through.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

from ..cpu import CPUJobSpec
from ..paths import guest_relative, resolve_inside, safe_copy_tree
from ..schema import Job


def stage_files(spec: CPUJobSpec, job_id: str, agent_dir: Path) -> tuple[CPUJobSpec, list[str]]:
    """Snapshot the upload and redirect the downloads of a job about to be created.

    Returns the spec to store and the upload entries left out (symlinks etc.).
    Raises ``ValueError`` or ``OSError`` and leaves nothing behind.
    """
    agent_dir = Path(agent_dir).resolve()
    workspace = agent_dir / "workspace"
    outgoing, incoming = agent_dir / "outgoing" / job_id, agent_dir / "incoming" / job_id
    skipped: list[str] = []
    downloads = []
    try:
        for n, download in enumerate(spec.downloads):
            target, rel = _in_workspace(workspace, download.local, "downloads.local")
            local = incoming / str(n) / rel
            local.parent.mkdir(parents=True, exist_ok=True)
            if target.is_dir():  # so a copy "into" a directory still works
                local.mkdir(parents=True, exist_ok=True)
            downloads.append(replace(download, local=str(local)))
        if spec.upload:
            source, _ = _in_workspace(workspace, spec.upload, "upload")
            if not source.is_dir():
                raise ValueError(f"upload must be an existing directory, got {spec.upload!r}")
            skipped = safe_copy_tree(source, outgoing)
            spec = replace(spec, upload=str(outgoing))
    except BaseException:
        for path in (outgoing, incoming):
            shutil.rmtree(path, ignore_errors=True)
        raise
    return replace(spec, downloads=tuple(downloads)), skipped


def collect_results(job: Job, exit_code: int) -> None:
    """Copy a finished job's downloads into the agent's workspace.

    Does nothing for jobs no agent spawned. Raises ``RuntimeError`` if a file
    cannot be placed, or is missing although the command succeeded.
    """
    for download in getattr(job.spec, "downloads", ()):
        incoming = _staging_dir(download.local, "incoming", job.id)
        if incoming is None:
            continue
        source, workspace = Path(download.local), incoming.parent.parent / "workspace"
        rel = str(Path(*source.relative_to(incoming).parts[1:]))
        try:
            if not source.exists() or (source.is_dir() and not any(source.iterdir())):
                if exit_code != 0:
                    continue  # the job failed before producing it
                raise ValueError(f"{download.remote!r} was not downloaded")
            target = resolve_inside(workspace, rel).relative_to(workspace.resolve())
            safe_copy_tree(source, workspace, str(target))
        except (OSError, ValueError) as e:
            raise RuntimeError(f"podctl run exited {exit_code}, but its results could not be "
                               f"copied to {rel!r} in the workspace: {e}") from e


def discard_files(job: Job) -> None:
    """Delete what :func:`stage_files` created. Safe to call for any job, twice."""
    upload = getattr(job.spec, "upload", None)
    found = [_staging_dir(upload, "outgoing", job.id)] if upload else []
    found += [_staging_dir(d.local, "incoming", job.id) for d in getattr(job.spec, "downloads", ())]
    for path in {p for p in found if p is not None}:
        shutil.rmtree(path, ignore_errors=True)


def _in_workspace(workspace: Path, path: str, field: str) -> tuple[Path, str]:
    """The file an agent means, and its path relative to the workspace as written."""
    try:
        if isinstance(path, str) and ".." in Path(path).parts:
            raise ValueError(f"path must not contain '..', got {path!r}")
        rel = guest_relative(path)
        return resolve_inside(workspace, rel), rel
    except ValueError as e:
        raise ValueError(f"{field}: {e}") from None


def _staging_dir(path: str, kind: str, job_id: str) -> Path | None:
    """The ``<kind>/<job id>`` directory that ``path`` is in, if it is in one.

    Job ids are random and assigned at spawn, so a match means this module
    wrote the path.
    """
    for parent in (Path(path), *Path(path).parents):
        if parent.name == job_id and parent.parent.name == kind:
            return parent
    return None

"""What an agent may start, and what it gets back.

Everything here runs on the host with arguments an agent chose, so a spawned
job gets an explicit allowlist of fields, no more tools than its parent, and
file paths that stay inside the parent's workspace.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from . import cpu_files
from .cpu import CPUJobSpec
from .ml import MLJobSpec
from .paths import resolve_inside, safe_copy_tree
from .pools import cost_info
from .schema import Job, JobKind, LifetimeMode
from .store import JobStore

# MLJobSpec.allowed_tools may use the older short name for spawning.
TOOL_ALIASES = {"cpu_job": "spawn_cpu_job", "ml_job": "spawn_ml_job"}

# How many ML generations below a root job may spawn further ML jobs:
# root -> child -> grandchild is allowed; the grandchild may not spawn.
MAX_ML_SPAWN_DEPTH = 2

# The rest of MLJobSpec is for the host: context.state in particular tells
# the cookbook staging hook which host files to copy.
ML_SPEC_KEYS = ("prompt", "model", "system_prompt", "max_turns",
                "max_trajectory_attachments", "allowed_tools")


def canonical_tools(tools: Iterable[str]) -> tuple[str, ...]:
    """Tool names with aliases resolved, in order, without duplicates."""
    return tuple(dict.fromkeys(TOOL_ALIASES.get(t, t) for t in tools))


def child_tools(job: Job, requested: object, known: Iterable[str]) -> tuple[str, ...]:
    """The tools a child of ``job`` gets: the parent's, or a subset of them."""
    assert isinstance(job.spec, MLJobSpec)  # only agents spawn
    parent = canonical_tools(job.spec.allowed_tools)  # empty means every tool
    if not requested and requested in (None, [], ()):
        return parent
    if not isinstance(requested, (list, tuple)) or not all(isinstance(t, str) for t in requested):
        raise ValueError("allowed_tools must be a list of tool names")
    wanted, available = canonical_tools(requested), parent or tuple(known)
    extra = [t for t in wanted if t not in available]
    if extra:
        raise ValueError(f"a child may only use tools you have; not available: {', '.join(extra)}")
    return wanted


def spawn_ml_job(store: JobStore, workspace: Path, job: Job, args: dict[str, Any],
                 known_tools: Iterable[str]) -> dict[str, Any]:
    spec_dict = args.get("spec")
    if not isinstance(spec_dict, dict):
        return {"error": "spawn_ml_job requires args.spec, an MLJobSpec JSON object"}
    spec_dict = dict(spec_dict)
    refused = sorted(str(k) for k in spec_dict if k not in ML_SPEC_KEYS)
    if refused:
        return {"error": f"spawn_ml_job: spec field(s) {', '.join(refused)} cannot be set by an "
                         f"agent; allowed: {', '.join(ML_SPEC_KEYS)}"}
    # Long prompts belong in a workspace file, not inside a JSON
    # string: relaying multi-KB text (e.g. a previous panel's SVG)
    # through JSON quoting is how replies get discarded.
    prompt_file = args.get("prompt_file")
    if prompt_file:
        if "prompt" in spec_dict:
            return {"error": "spawn_ml_job: pass prompt_file or spec.prompt, not both"}
        try:
            target = resolve_inside(workspace, str(prompt_file))
            if not target.is_file():
                raise FileNotFoundError("no such file")
            spec_dict["prompt"] = target.read_text(encoding="utf-8")
        except (OSError, ValueError) as e:
            return {"error": f"cannot read prompt_file {prompt_file!r}: {e}"}
    try:
        spec_dict["allowed_tools"] = child_tools(job, spec_dict.get("allowed_tools"), known_tools)
        ml_spec = MLJobSpec.from_dict(spec_dict)
    except Exception as e:
        return {"error": f"invalid MLJobSpec: {e}"}
    if ml_depth(store, job) >= MAX_ML_SPAWN_DEPTH:
        return {"error": f"ML spawn depth cap reached ({MAX_ML_SPAWN_DEPTH}); "
                         "this job may not spawn further ML jobs"}
    # The child has its own isolated workspace, so there is nothing to
    # stage; the parent's prompt is the only channel to it.
    child = store.create_job(ml_spec, owner_id=job.owner_id, parent_job_id=job.id,
                             name=args.get("name"))
    return {"ok": True, "job_id": child.id, "name": child.name, "status": child.status.value}


def spawn_cpu_job(store: JobStore, workspace: Path, job: Job, args: dict[str, Any]) -> dict[str, Any]:
    spec_dict = args.get("spec")
    if not isinstance(spec_dict, dict):
        return {"error": "spawn_cpu_job requires args.spec, a CPUJobSpec JSON object"}
    try:
        cpu_spec = CPUJobSpec.from_dict(spec_dict)
    except Exception as e:
        return {"error": f"invalid CPUJobSpec: {e}"}
    if cpu_spec.lifetime is LifetimeMode.NO_TERMINATE:
        return {"error": "spawn_cpu_job: lifetime no_terminate is only for the operator; your pods "
                         "are paid from a budget and always end. Leave lifetime out"}
    job_id = uuid.uuid4().hex
    try:
        cpu_spec, skipped = cpu_files.stage_files(cpu_spec, job_id, workspace.parent)
    except (OSError, ValueError) as e:
        return {"error": f"spawn_cpu_job: {e}. Paths must be relative to your workspace "
                         "and stay inside it"}
    child = store.create_job(cpu_spec, owner_id=job.owner_id, parent_job_id=job.id, job_id=job_id)
    result: dict[str, Any] = {"ok": True, "job_id": child.id, "name": child.name, "status": child.status.value,
                              **cost_info(store, child)}
    if skipped:
        result["not_uploaded"] = skipped[:20]
        result["note"] = (f"{len(skipped)} upload entries were left out: only regular files are "
                          "uploaded, not symlinks. Copy the target into place if you need it.")
    return result


def ml_depth(store: JobStore, job: Job) -> int:
    """Count ML ancestors: a root job has depth 0, its ML child 1."""
    depth = 0
    seen = {job.id}
    current = job
    while current.parent_job_id and current.parent_job_id not in seen:
        seen.add(current.parent_job_id)
        try:
            parent = store.get_job(current.parent_job_id)
        except Exception:
            break
        if parent.kind is JobKind.ML:
            depth += 1
        current = parent
    return depth


def collect_child_outputs(store: JobStore, agents_root: Path, job: Job) -> None:
    """Copy a finished child's workspace into its parent's workspace.

    Children run in isolated workspaces the parent cannot see, so on
    success their files land in the parent's ``children/<job_id>/``
    where the parent can read_file them (e.g. a panel SVG to stitch).
    Best-effort: a collection failure must not fail a job that just
    succeeded. Only the child's own regular files are copied: symlinks are
    left out, and its ``children/`` subdirs hold its children's outputs.
    """
    if not job.parent_job_id:
        return
    try:
        parent = store.get_job(job.parent_job_id)
    except Exception:
        return
    src = agents_root / job.id / "workspace"
    if parent.kind is not JobKind.ML or not src.is_dir():
        return
    try:
        safe_copy_tree(src, agents_root / parent.id / "workspace", f"children/{job.id}",
                       skip=("children",))
    except OSError:
        return

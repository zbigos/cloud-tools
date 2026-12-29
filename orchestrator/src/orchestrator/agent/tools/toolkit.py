"""The ``validate`` and ``make_view`` tools, and how a toolkit script is run.

The scripts are in the folder that the job's stage names (``cookbook/toolkit/``). They run
on the host, outside the sandbox, so every path an agent gives is resolved before a script
sees it.
"""

from __future__ import annotations

import subprocess
from typing import Any

from ...paths import find_escaping_link, resolve_guest
from ..protocol import truncate
from .context import ToolContext
from .review import crosscheck_promotions


def run_script(ctx: ToolContext, script: str, argv: list[str], *,
               timeout_s: float) -> dict[str, Any]:
    """Run a toolkit script host-side with the workspace as CWD.

    The agent never runs Python itself: these tools wrap the
    canonical scripts (crop.py, validate.py, make_view.py) so the
    prompt rules (meta.json geometry, deskew cache, manifest) hold
    by construction. CWD is the workspace so ``work/<stem>/``
    lookups and the deskew cache resolve exactly as the scripts
    expect.
    """
    toolkit = ctx.stage.toolkit
    if toolkit is None:
        return {"error": f"{script} needs a staged toolkit (cookbook stage)"}
    script_path = toolkit / script
    if not script_path.is_file():
        return {"error": f"toolkit script not found: {script_path}"}
    if link := find_escaping_link(ctx.workspace):  # the script would follow it
        return {"error": f"{script}: remove the symlink {link!r}, it leads outside /workspace"}
    try:
        proc = subprocess.run(
            [ctx.python, "-I", str(script_path), *argv],
            cwd=ctx.workspace, capture_output=True, text=True,
            timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"error": f"{script} timed out after {timeout_s:.0f}s"}
    except OSError as e:
        return {"error": f"could not run {script}: {e}"}
    return {"returncode": proc.returncode,
            "stdout": truncate(proc.stdout), "stderr": truncate(proc.stderr),
            "ok": proc.returncode == 0}


def validate(ctx: ToolContext, args: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
    """Structural check of a transcription JSON (toolkit/validate.py).

    Returns the validator's stdout (word counts, confidence
    percentages, structural errors) and ``ok``. ``strict`` also
    gates on the hard bar (>=90% certain, <=5% uncertain, <=5%
    gave_up); the ~95% figure is an aim, never a gate.

    Read-back gate: the file must have been read with ``read_file``
    after the last ``write_file`` to it -- agents skipped this
    self-check repeatedly, hand-counting stats instead. With
    ``promotions`` given, validate.py checks the promotion log's
    indices/fields, and the runtime cross-checks each cited crop
    against the crop manifest and the agent's own read history
    (see ``review.py`` for what that means for a validator).
    """
    path = args.get("path")
    if not isinstance(path, str) or not path.strip():
        return {"error": "validate requires args.path"}
    target, path = resolve_guest(ctx.workspace, path)
    if not target.is_file():
        return {"error": f"no such file: {path}"}
    state = ctx.store.get_ml_context(ctx.job.id).state
    if path not in list(state.get("verified_reads", [])):
        return {"error": f"read-back gate: read {path} with read_file "
                         "after your last write before validating it "
                         "-- re-read the file you wrote and check it, "
                         "then call validate again"}
    argv = [str(target)]
    if args.get("strict"):
        argv.append("--strict")
    promotions = args.get("promotions")
    if promotions:
        prom_host, promotions = resolve_guest(ctx.workspace, promotions)
        if not prom_host.is_file():
            return {"error": f"no such promotions file: {promotions}"}
        argv += ["--promotions", str(prom_host)]
    result = run_script(ctx, "validate.py", argv, timeout_s=timeout_s)
    if promotions and result.get("ok") is not None:
        crosscheck = crosscheck_promotions(
            ctx.workspace, target, prom_host, state.get("image_reads", {}))
        result["promotion_crosscheck"] = crosscheck
        if crosscheck["problems"]:
            result["ok"] = False
            result["promotion_problems"] = crosscheck["problems"]
    return result


def make_view(ctx: ToolContext, args: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
    """Secondary double-check view of an image (toolkit/make_view.py).

    ``kind`` is ``binarize`` (threshold), ``invert``, or
    ``contrast`` (percentile stretch). Writes a new JPEG next to
    the source (``<name>.<kind>.jpg``) unless ``out`` is given.
    Double-checks only: the grayscale crop is always the primary
    evidence.
    """
    path = args.get("path")
    kind = str(args.get("kind", "")).lower()
    if not isinstance(path, str) or not path.strip():
        return {"error": "make_view requires args.path"}
    if kind not in ("binarize", "invert", "contrast"):
        return {"error": f"kind must be binarize|invert|contrast, got {kind!r}"}
    target, path = resolve_guest(ctx.workspace, path)
    if not target.is_file():
        return {"error": f"no such file: {path}"}
    if args.get("out"):
        out = args["out"]
    else:  # next to the source: work/.../band00.jpg -> band00.binarize.jpg
        out = str(target.with_name(f"{target.stem}.{kind}.jpg")
                  .relative_to(ctx.workspace.resolve()))
    out_host, out = resolve_guest(ctx.workspace, out)
    result = run_script(
        ctx, "make_view.py",
        [str(target), "--kind", kind, "--out", str(out_host)], timeout_s=timeout_s)
    if result.get("ok"):
        result["out"] = out
    return result

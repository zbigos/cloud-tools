"""The ``crop`` tool: detail crops of the original scan, cut by the toolkit's ``crop.py``."""

from __future__ import annotations

from typing import Any

from ...paths import is_plain_name, resolve_guest
from .context import ToolContext
from .toolkit import run_script


def crop(ctx: ToolContext, args: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
    """1:1 detail crop from the original scan, deskewed, JPEG q95.

    Forms (exactly one): ``{"band": N}`` (whole band N, 0-based, from
    meta.json), ``{"line": K}`` (one detected text line K, geometry
    from meta.json's per-line entries -- ``{"band": N, "line": K}``
    also works, the line geometry wins), ``{"name", "x0", "y0",
    "x1", "y1"}`` (single rectangle), or ``{"specs": [...]}``
    (batched, one deskew pass; specs may use ``{"name", "band": N}``
    or ``{"name", "line": K}`` instead of coordinates). ``pad``
    (default 40) adds px on all sides; ``out_dir`` defaults to
    ``work/<stem>/crops``. The script reports which meta.json bands
    each crop overlaps in its manifest entries.
    """
    stage = ctx.stage
    if stage.scan is None:
        return {"error": "crop needs a staged scan (cookbook stage)"}
    specs = args.get("specs")
    for item in (args, *(specs if isinstance(specs, list) else ())):  # the script writes <out_dir>/<name>.jpg
        name = item.get("name") if isinstance(item, dict) else None
        if name and not is_plain_name(str(name)):
            return {"error": f"name must be a plain file name, got {name!r}"}
    argv = [str(stage.scan)]
    try:
        pad = int(args.get("pad", 40))
    except (TypeError, ValueError):
        return {"error": "pad must be an integer"}
    argv += ["--pad", str(pad)]
    out_dir = args.get("out_dir") or f"work/{stage.stem or ''}/crops"
    out_host, out_dir = resolve_guest(ctx.workspace, out_dir)
    argv += ["--out-dir", str(out_host)]
    if "line" in args:
        try:
            line = int(args["line"])
        except (TypeError, ValueError):
            return {"error": "line must be an integer"}
        argv += ["--line", str(line)]
        argv += ["--name", str(args.get("name") or f"line_{line:02d}_full")]
    elif "band" in args:
        try:
            argv += ["--band", str(int(args["band"]))]
        except (TypeError, ValueError):
            return {"error": "band must be an integer"}
        argv += ["--name", str(args.get("name") or f"band_{int(args['band']):02d}_full")]
    elif "specs" in args:
        if not isinstance(specs, list) or not specs:
            return {"error": "specs must be a non-empty list"}
        for spec in specs:
            if not isinstance(spec, dict) or "name" not in spec:
                return {"error": f"bad spec (needs 'name'): {spec!r}"}
            try:
                if "band" in spec:
                    argv += ["--band-spec", f"{spec['name']}:{int(spec['band'])}"]
                elif "line" in spec:
                    argv += ["--line-spec", f"{spec['name']}:{int(spec['line'])}"]
                else:
                    argv += ["--spec",
                             f"{spec['name']}:{int(spec['x0'])}:{int(spec['y0'])}:"
                             f"{int(spec['x1'])}:{int(spec['y1'])}"]
            except (KeyError, TypeError, ValueError):
                return {"error": f"bad spec (needs name + band/line or "
                                 f"x0/y0/x1/y1): {spec!r}"}
    elif all(k in args for k in ("x0", "y0", "x1", "y1")):
        try:
            # before the options, or argparse in Python 3.11 rejects them
            argv[1:1] = [str(int(args[k])) for k in ("x0", "y0", "x1", "y1")]
        except (TypeError, ValueError):
            return {"error": "x0/y0/x1/y1 must be integers"}
        argv += ["--name", str(args.get("name") or f"crop_{args['x0']}_{args['y0']}_{args['x1']}_{args['y1']}")]
    else:
        return {"error": "crop needs 'line', 'band', 'specs', or x0/y0/x1/y1"}
    result = run_script(ctx, "crop.py", argv, timeout_s=timeout_s)
    if result.get("ok"):
        result["out_dir"] = out_dir
        # A crop resets the read_image duplicate-view warning.
        context = ctx.store.get_ml_context(ctx.job.id)
        context.state["crop_count"] = int(context.state.get("crop_count", 0)) + 1
        ctx.store.set_ml_context(ctx.job.id, context)
    return result

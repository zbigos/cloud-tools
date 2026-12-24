"""The ``exec`` tool: a shell command in the sandbox."""

from __future__ import annotations

from typing import Any

from ..protocol import truncate
from .context import ToolContext


def exec_command(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Run ``command``. A non-zero exit or a timeout is a normal result, not an error."""
    result = ctx.sandbox.exec(str(args["command"]),
                              timeout_s=float(args.get("timeout_s", ctx.exec_timeout_s)))
    return {"returncode": result.returncode, "timed_out": result.timed_out,
            "stdout": truncate(result.stdout), "stderr": truncate(result.stderr)}

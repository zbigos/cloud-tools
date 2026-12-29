"""Runs one tool call of an agent, if its job may use the tool."""

from __future__ import annotations

from typing import Any

from ...ml import MLJobSpec
from .aliases import TOOL_ALIASES, canonical_tools
from .context import ToolContext
from .registry import TOOL_NAMES, TOOLS


def dispatch(ctx: ToolContext, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """The tool's result. Whatever goes wrong comes back as ``{"error": ...}``, never as an exception."""
    assert isinstance(ctx.job.spec, MLJobSpec)  # only agents call tools
    tool = TOOL_ALIASES.get(tool, tool)
    allowed = canonical_tools(ctx.job.spec.allowed_tools) or TOOL_NAMES
    if tool not in allowed:
        return {"error": f"tool {tool!r} is not allowed for this job. "
                         f"Your allowed tools are: {', '.join(allowed)}. "
                         "Do not retry with a different spelling of this "
                         "tool -- use one of the allowed tools instead."}
    if tool not in TOOLS:  # allowed_tools itself names a tool that doesn't exist
        return {"error": f"unknown tool {tool!r}; available: {', '.join(TOOL_NAMES)}"}
    try:
        return TOOLS[tool].run(ctx, args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

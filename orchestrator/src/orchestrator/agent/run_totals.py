"""Per-run counters kept in an ML job's context state, and how to read them back.

The reasoning trace is a ring of the last 50 turns, so summing it understates
any longer run. These totals are updated once per turn and never trimmed.
"""

from __future__ import annotations

import json
from typing import Any

from ..ml import MLContext
from ..schema import Job

KEY = "totals"


def add(state: dict[str, Any], prompt_tokens: int | None,
        completion_tokens: int | None) -> None:
    """Count one model turn in ``state`` (mutated in place)."""
    totals = state.setdefault(KEY, {"turns": 0, "prompt_tokens": 0, "completion_tokens": 0})
    totals["turns"] += 1
    totals["prompt_tokens"] += prompt_tokens or 0
    totals["completion_tokens"] += completion_tokens or 0


def summarize(job: Job, ctx: MLContext) -> dict[str, Any]:
    """What one run cost and how often it went wrong.

    Jobs from before the counters existed fall back to the trace; if the
    trace was trimmed, ``partial`` is true and turns and tokens are lower bounds.
    """
    trace = ctx.state.get("trace") or []
    totals = ctx.state.get(KEY)
    partial = False
    if not totals:
        totals = {"turns": len(trace),
                  "prompt_tokens": sum(e.get("prompt_tokens") or 0 for e in trace),
                  "completion_tokens": sum(e.get("completion_tokens") or 0 for e in trace)}
        partial = bool(trace) and (trace[0].get("turn") or 1) > 1
    results = [m for m in ctx.messages if m.role == "tool"]
    loops = sum(m.name == "loop" for m in results)
    parses = sum(m.name == "parse" for m in results)
    # The discard that ends a run is only in the job's error, not in the messages.
    error = job.error or ""
    loops += "consecutive looping replies" in error
    parses += "consecutive unparseable replies" in error
    return {**totals, "partial": partial, "status": job.status.value,
            "tool_errors": sum(_is_error(m.content) for m in results
                               if m.name not in ("loop", "parse")),
            "loop_discards": loops, "parse_failures": parses}


def _is_error(content: str) -> bool:
    try:
        result = json.loads(content)
    except ValueError:  # a long result is cut mid-JSON
        return content.startswith('{"error"')
    if not isinstance(result, dict):
        return False
    images = result.get("images")
    return "error" in result or (
        isinstance(images, list) and any(isinstance(i, dict) and "error" in i for i in images))

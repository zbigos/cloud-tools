"""An agent's trace as text: the overview, and the turns and messages in full."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from ..ml import ChatMessage, MLContext, MLJobSpec
from ..schema import Job


def _format_elapsed(seconds: float | None) -> str:
    """Compact duration since job creation, e.g. '45s', '12m 03s', '1h 02m 03s'."""
    if seconds is None or seconds < 0:
        return "-"
    total = int(seconds)
    if total >= 3600:
        return f"{total // 3600}h {total % 3600 // 60:02d}m {total % 60:02d}s"
    if total >= 60:
        return f"{total // 60}m {total % 60:02d}s"
    return f"{total}s"


def _compact_action(action: object) -> str:
    """One-token action label for the overview index: tool name, 'final',
    or 'discarded' for replies that never parsed into an action."""
    if action is None:
        return "discarded"
    if isinstance(action, dict):
        if "tool" in action:
            return str(action["tool"])
        if "final" in action:
            return "final"
    return "-"


def _parse_iso(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


def _turn_elapsed(job: Job, ctx: MLContext, position: int) -> str:
    """Seconds between job creation and the assistant message for the
    trace entry at 0-based ``position`` (the Nth assistant message
    corresponds to the Nth trace entry, including discarded replies)."""
    assistants = [m for m in ctx.messages if m.role == "assistant"]
    if position >= len(assistants):
        return "-"
    stamp = _parse_iso(assistants[position].created_at)
    if stamp is None or stamp.tzinfo is None:
        return "-"
    return _format_elapsed((stamp - job.created_at).total_seconds())


def _trace_header(job: Job, ctx: MLContext) -> list[str]:
    assert isinstance(job.spec, MLJobSpec)  # only agents have a trace
    lines = [f"job {job.id} ({job.name}) status={job.status.value} "
             f"model={job.spec.model} version={ctx.version}",
             f"created={job.created_at.isoformat()} updated={job.updated_at.isoformat()}"]
    if job.error:
        lines.append(f"error: {job.error}")
    if ctx.summary:
        lines.append(f"summary: {ctx.summary}")
    return lines


def render_overview(job: Job, ctx: MLContext, trace: list[dict[str, Any]]) -> str:
    """Totals, and one line per turn. No replies or reasoning."""
    parse_failures = sum(1 for e in trace if e.get("action") is None)
    disallowed = sum(1 for m in ctx.messages
                     if m.role == "tool" and "is not allowed" in m.content)
    lines = _trace_header(job, ctx)
    lines.append(
        f"turns={len(trace)} messages={len(ctx.messages)} "
        f"parse_failures={parse_failures} disallowed_tool_attempts={disallowed}")
    lines.append(
        f"total_prompt_tokens={sum(e.get('prompt_tokens') or 0 for e in trace)} "
        f"total_completion_tokens={sum(e.get('completion_tokens') or 0 for e in trace)} "
        f"context_tokens={ctx.state.get('context_tokens')} "
        f"total_reply_chars={sum(len(e.get('reply') or '') for e in trace)}")
    rows = []
    for pos, entry in enumerate(trace):
        rows.append((str(entry.get("turn")), _compact_action(entry.get("action")),
                     "-" if entry.get("prompt_tokens") is None
                     else str(entry["prompt_tokens"]),
                     "-" if entry.get("completion_tokens") is None
                     else str(entry["completion_tokens"]),
                     str(len(entry.get("reply") or "")),
                     str(len(entry.get("reasoning") or "")),
                     _turn_elapsed(job, ctx, pos)))
    widths = [max(len(header), *(len(r[i]) for r in rows)) for i, header in enumerate(
        ("turn", "action", "prompt_tok", "compl_tok", "reply_ch", "reason_ch", "elapsed"))]
    fmt = "  ".join(f"{{:{w}s}}" for w in widths)
    lines.append(fmt.format(*("turn", "action", "prompt_tok", "compl_tok",
                              "reply_ch", "reason_ch", "elapsed")))
    lines.extend(fmt.format(*row) for row in rows)
    return "\n".join(lines)


def render_detail(job: Job, ctx: MLContext, trace: list[dict[str, Any]],
                   messages: list[ChatMessage], show_messages: bool,
                   lo: int | None, hi: int | None) -> str:
    """The given turns with reasoning and reply in full, after the given messages if asked for.

    ``trace`` and ``messages`` are already cut to the span; ``lo`` and ``hi`` only label it."""
    lines = _trace_header(job, ctx)
    if show_messages:
        if lo is None and hi is None:
            lines.append("--- messages (all) ---")
        else:
            lines.append(f"--- messages [{lo or 1}-{hi if hi is not None else 'end'}] ---")
        if not messages:
            lines.append("no messages in range")
        for i, m in enumerate(messages, start=1):
            suffix = f" [images: {', '.join(x.get('path', '?') for x in m.images)}]" \
                if m.images else ""
            lines.append(f"[{lo + i - 1 if lo else i}] {m.role}: {m.content}{suffix}")
    if lo is None and hi is None:
        lines.append("--- trace (all turns) ---")
    else:
        lines.append(f"--- trace turns [{lo or 1}-{hi if hi is not None else 'end'}] ---")
    if not trace:
        lines.append("no turns in range")
    for entry in trace:
        meta = ""
        if entry.get("prompt_tokens") is not None:
            meta += f" prompt_tokens={entry['prompt_tokens']}"
        if entry.get("completion_tokens") is not None:
            meta += f" completion_tokens={entry['completion_tokens']}"
        action = "None" if entry.get("action") is None else \
            json.dumps(entry["action"], ensure_ascii=False, default=str)
        lines.append(f"[turn {entry.get('turn')}] action={action}{meta}")
        if entry.get("reasoning"):
            lines.append(f"  reasoning: {entry['reasoning']}")
        lines.append(f"  reply: {entry.get('reply', '')}")
    return "\n".join(lines)

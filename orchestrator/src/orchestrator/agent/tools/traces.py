"""The ``read_trace`` tool: what another agent job did, from the database only.

A trace has two parts. The *conversation* is every message in order (system and
user prompts, actions, tool results). The *turns* are the raw replies with
their reasoning; only the last 50 of a job are kept.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any, TypeVar

from ...ml import ChatMessage, MLContext, MLJobSpec
from ...paths import resolve_guest
from ...schema import Job
from ..protocol import truncate
from .context import ToolContext

_TURN_SPAN = ("start_turn", "end_turn")
_MESSAGE_SPAN = ("start_message", "end_message")

Turn = dict[str, Any]
T = TypeVar("T")


def read_trace(ctx: ToolContext, args: dict[str, Any], *, inline_chars: int) -> dict[str, Any]:
    """Read another ML job's trace.

    - ``{"overview": true}``: counts, totals and one row per turn, no dump.
    - ``start_turn``/``end_turn`` (the turn numbers of the overview) return
      only those turns, ``start_message``/``end_message`` (from 1) only those
      messages, and both together both. Bounds are inclusive, and a missing
      one is open. Without any bound the whole trace is returned.
    - ``dump`` (default true) writes the same, uncut, to ``dump_to`` or
      ``traces/<job_id>.<json|txt>`` and returns its path.
    - ``inline_chars`` caps each message, reply and reasoning in the result itself, so that
      one long message doesn't push out the rest.
    """
    target_id = str(args.get("job_id", ""))
    if not target_id:
        return {"error": "read_trace requires args.job_id"}
    if target_id == ctx.job.id:
        return {"error": "read_trace cannot read your own trace; use your conversation"}
    fmt = str(args.get("format", "json")).lower()
    if fmt not in ("json", "text"):
        return {"error": f"format must be 'json' or 'text', got {fmt!r}"}
    target = ctx.store.get_job(target_id)
    if not isinstance(target.spec, MLJobSpec):
        return {"error": f"job {target_id} is a {target.kind.value} job; only ML jobs have traces"}
    context = ctx.store.get_ml_context(target_id)
    kept: list[Turn] = context.state.get("trace", [])
    spans = {key: args[key] for key in (*_TURN_SPAN, *_MESSAGE_SPAN)
             if args.get(key) is not None}
    if args.get("overview") and not spans:
        return _overview(target, target.spec.model, context, kept, fmt)

    try:
        bounds = {key: int(value) for key, value in spans.items()}
    except (TypeError, ValueError):
        return {"error": "span bounds must be integers"}
    want_turns = not spans or any(key in spans for key in _TURN_SPAN)
    want_messages = not spans or any(key in spans for key in _MESSAGE_SPAN)
    messages = _span(enumerate(context.messages, 1), bounds, _MESSAGE_SPAN) if want_messages else []
    turns = (_span(((_number(turn, i), turn) for i, turn in enumerate(kept, 1)), bounds, _TURN_SPAN)
             if want_turns else [])
    record = {"job_id": target.id, "name": target.name, "status": target.status.value,
              "model": target.spec.model, "summary": context.summary, "version": context.version,
              "messages": [m.to_dict() for m in messages], "trace": turns}
    if fmt == "json":
        text = json.dumps(record, ensure_ascii=False, indent=2)
        inline = json.dumps(_capped(record, inline_chars), ensure_ascii=False, indent=2)
    else:
        text = _as_text(record, messages, turns, None)
        inline = _as_text(record, messages, turns, inline_chars)
    result: dict[str, Any] = {
        "ok": True, "job_id": target.id, "name": target.name, "status": target.status.value,
        "messages": len(messages), "trace_entries": len(turns), "format": fmt,
        "trace": truncate(inline)}
    if spans and want_turns and not turns:
        numbers = [_number(turn, i) for i, turn in enumerate(kept, 1)]
        result["note"] = ("no turns in that span; kept are turns "
                          f"{numbers[0]} to {numbers[-1]}" if numbers else "this job has no turns yet")
    if args.get("dump", True):
        dump_to = args.get("dump_to") or f"traces/{target_id}.{'json' if fmt == 'json' else 'txt'}"
        dest, name = resolve_guest(ctx.workspace, dump_to)
        if dest.exists() and not dest.is_file():
            return {"error": f"not a regular file: {name}"}
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        result["path"] = name
    return result


def _number(turn: Turn, position: int) -> int:
    number = turn.get("turn")
    return number if isinstance(number, int) else position


def _span(items: Iterable[tuple[int, T]], bounds: dict[str, int],
             keys: tuple[str, str]) -> list[T]:
    low, high = (bounds.get(key) for key in keys)
    return [item for number, item in items
            if (low is None or number >= low) and (high is None or number <= high)]


def _overview(target: Job, model: str, ctx: MLContext, kept: list[Turn], fmt: str) -> dict[str, Any]:
    index = [{
        "turn": e.get("turn"), "action": e.get("action"),
        "prompt_tokens": e.get("prompt_tokens"),
        "completion_tokens": e.get("completion_tokens"),
        "reply_chars": len(e.get("reply") or ""),
        "reasoning_chars": len(e.get("reasoning") or ""),
    } for e in kept]
    head = {"job_id": target.id, "name": target.name, "status": target.status.value}
    counts = {
        "turns": len(kept), "messages": len(ctx.messages),
        "context_tokens": ctx.state.get("context_tokens"),
        "total_prompt_tokens": sum(e.get("prompt_tokens") or 0 for e in kept),
        "total_completion_tokens": sum(e.get("completion_tokens") or 0 for e in kept)}
    if fmt == "json":
        return {"ok": True, **head, "model": model, "summary": ctx.summary,
                "version": ctx.version, **counts, "index": index}
    lines = [f"job {target.id} ({target.name}) status={target.status.value} model={model} "
             + " ".join(f"{key}={value}" for key, value in counts.items())]
    if ctx.summary:
        lines.append(f"summary: {ctx.summary}")
    lines += [f"  turn {row['turn']}: " + " ".join(f"{k}={v}" for k, v in row.items() if k != "turn")
              for row in index]
    return {"ok": True, **head, "turns": counts["turns"], "messages": counts["messages"],
            "context_tokens": counts["context_tokens"], "trace": truncate("\n".join(lines))}


def _cap(value: str, cap: int | None) -> str:
    if cap is None or len(value) <= cap:
        return value
    return value[:cap] + f"...[inline truncated at {cap} chars; see dump file]"


def _capped(record: dict[str, Any], cap: int) -> dict[str, Any]:
    return {**record,
            "messages": [{**m, "content": _cap(str(m.get("content", "")), cap)}
                         for m in record["messages"]],
            "trace": [{**t, "reply": _cap(str(t.get("reply", "")), cap),
                       "reasoning": _cap(str(t.get("reasoning", "")), cap)}
                      for t in record["trace"]]}


def _as_text(record: dict[str, Any], messages: list[ChatMessage], turns: list[Turn],
             cap: int | None) -> str:
    lines = [f"job {record['job_id']} ({record['name']}) status={record['status']} "
             f"model={record['model']} version={record['version']}"]
    if record["summary"]:
        lines.append(f"summary: {record['summary']}")
    for m in messages:
        images = ", ".join(i.get("path", "?") for i in m.images)
        lines.append(f"{m.role}: {_cap(m.content, cap)}" + (f" [images: {images}]" if images else ""))
    if turns:
        lines.append("--- raw reply trace (reasoning + verbatim replies) ---")
    for turn in turns:
        tokens = "".join(f" {key}={turn[key]}" for key in ("prompt_tokens", "completion_tokens")
                         if turn.get(key) is not None)
        lines.append(f"[turn {turn.get('turn')}] action={turn.get('action')}{tokens}")
        if turn.get("reasoning"):
            lines.append(f"  reasoning: {_cap(turn['reasoning'], cap)}")
        lines.append(f"  reply: {_cap(turn.get('reply', ''), cap)}")
    return "\n".join(lines)

"""The ``write_file`` and ``read_file`` tools.

``ctx.state["verified_reads"]`` lists the files an agent has read since it last
wrote them. ``validate`` refuses any other file (see ``toolkit.py``).
"""

from __future__ import annotations

import json
from typing import Any

from ...paths import resolve_guest
from ..protocol import MAX_TOOL_OUTPUT_CHARS
from .context import ToolContext

# Part of the result that is not content: names, numbers and the note.
_OVERHEAD_CHARS = 600


def write_file(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Write or append to a text file, creating its folders. ``validate`` wants it read again after."""
    target, name = resolve_guest(ctx.workspace, args["path"])
    content = str(args["content"])
    if target.exists() and not target.is_file():  # opening a FIFO would hang
        return {"error": f"not a regular file: {name}"}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a" if args.get("append") else "w", encoding="utf-8") as fh:
        fh.write(content)
    # What was read before this write no longer counts as a read-back.
    context = ctx.store.get_ml_context(ctx.job.id)
    context.state["verified_reads"] = [p for p in context.state.get("verified_reads", []) if p != name]
    ctx.store.set_ml_context(ctx.job.id, context)
    result: dict[str, Any] = {"ok": True, "path": name, "bytes": len(content.encode()),
                              "append": bool(args.get("append"))}
    if len(content) > 12000:
        result["size_hint"] = (
            f"large write ({len(content)} chars): a single generation "
            "this long risks truncation mid-write. The file keeps a "
            "valid prefix -- read it back and append the remainder "
            "if needed, or split the next write.")
    return result


def read_file(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """One page of a text file, in whole lines.

    ``start_line`` counts from 0; ``offset`` is an alias, because models guess
    it, and ignoring it would serve the same page again. ``start_char`` starts
    inside that line. When there is more to read, the result has ``truncated``
    and ``next_start_line``, plus ``next_start_char`` if the page ends inside
    a line that is too long for one result.
    """
    target, name = resolve_guest(ctx.workspace, args["path"])
    if not target.is_file():
        return {"error": f"no such file: {name}"}
    try:
        start = max(0, int(args.get("start_line", args.get("offset", 0)) or 0))
        char = max(0, int(args.get("start_char", 0) or 0))
        limit = args.get("max_lines")
        limit = max(1, int(limit)) if limit is not None else None
    except (TypeError, ValueError):
        return {"error": "start_line / offset / start_char / max_lines must be integers"}
    context = ctx.store.get_ml_context(ctx.job.id)
    verified = list(context.state.get("verified_reads", []))
    if name not in verified:
        context.state["verified_reads"] = [*verified, name]
        ctx.store.set_ml_context(ctx.job.id, context)
    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines(keepends=True)
    budget = MAX_TOOL_OUTPUT_CHARS - _OVERHEAD_CHARS - _json_length(name)
    return {"path": name, **page(lines, start, char, limit, max(budget, 1000)),
            "lines": len(lines), "total_chars": len(text)}


def page(lines: list[str], start: int, char: int, limit: int | None,
         budget: int) -> dict[str, Any]:
    """The lines from ``start`` on that fit into ``budget`` characters of JSON."""
    end = len(lines) if limit is None else min(len(lines), start + limit)
    content, row, cut = "", start, 0
    for row in range(start, end):
        line = lines[row][char:] if row == start else lines[row]
        size = _json_length(line)
        if size > budget:
            if row == start:  # not even one line fits: stop inside it
                content = _prefix(line, budget)
                cut = char + len(content)
            break
        content += line
        budget -= size
    else:
        row = max(start, end)
    result: dict[str, Any] = {"content": content, "start_line": start,
                              "returned_lines": 1 if cut else row - start}
    if start >= len(lines) > 0:
        result["note"] = (f"start_line {start} is past the end: the file has {len(lines)} lines, "
                          f"numbered 0 to {len(lines) - 1}")
    elif row < len(lines):
        result.update(truncated=True, next_start_line=row)
        note = f'there is more: call again with "start_line": {row}'
        if cut:
            result["next_start_char"] = cut
            note += f', "start_char": {cut}'
        result["note"] = f"{note} (lines count from 0)"
    return result


def _json_length(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False)) - 2


def _prefix(line: str, budget: int) -> str:
    """The longest start of ``line`` that fits into ``budget`` characters of JSON."""
    low, high = 1, min(len(line), budget)
    while low < high:
        middle = (low + high + 1) // 2
        if _json_length(line[:middle]) <= budget:
            low = middle
        else:
            high = middle - 1
    return line[:low]

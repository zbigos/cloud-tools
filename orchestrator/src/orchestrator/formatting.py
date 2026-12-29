"""Turns values into text for the web pages. Everything returned is safe HTML text."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any

from .templates import render


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _bar(pct: Any) -> str:
    """Old-school ASCII progress bar: ten cells, no colour."""
    try:
        filled = max(0, min(10, round(float(pct) / 10)))
    except (TypeError, ValueError):
        filled = 0
    return "[" + "█" * filled + "░" * (10 - filled) + "]"


def _pretty(content: str) -> str:
    """Pretty-print JSON-looking content, decoding \\uXXXX and \\n escapes.

    Stored canonical actions / tool results are JSON strings; rendering
    them raw shows escape sequences instead of the Polish text and
    real newlines. Non-JSON content passes through verbatim.
    """
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError):
        return content
    if isinstance(parsed, (dict, list)):
        return json.dumps(parsed, ensure_ascii=False, indent=2)
    return content


# Fallback estimate only, for jobs whose backend reported no usage:
# vision token allowance per attached image (bands/crops are 3500px
# wide) plus the standard chars/4 text heuristic.
_IMAGE_TOKENS_EST = 1500


def _estimate_context_tokens(ctx: Any) -> int:
    chars = sum(len(m.content) for m in ctx.messages)
    images = sum(len(m.images) for m in ctx.messages)
    return -(-chars // 4) + _IMAGE_TOKENS_EST * images  # ceil(chars / 4)


def _fmt_context(tokens: int, *, estimated: bool = False) -> str:
    mark = "~" if estimated else ""
    if tokens >= 1000:
        return f"{mark}{tokens / 1000:g}k tok"
    return f"{mark}{tokens} tok"


def _fmt_dt(dt: Any) -> str:
    return _esc(dt) if dt else "—"


def _elapsed(dt: Any, since: Any) -> str:
    """Time from ``since`` to ``dt`` (ISO strings or datetimes), e.g. '12m 03s'."""
    def _parse(value: Any) -> datetime | None:
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return None
        return None
    start, end = _parse(since), _parse(dt)
    if start is None or end is None:
        return "—"
    seconds = max(0.0, (end - start).total_seconds())
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"
    return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60):02d}m"


def _age(dt: Any) -> str:
    if not dt:
        return "—"
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt)
        except ValueError:
            return _esc(dt)
    try:
        seconds = (datetime.now(timezone.utc) - dt).total_seconds()
    except TypeError:
        return _esc(dt)
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m"


def _rate(rate: float | None) -> str:
    return f"${rate:g}/hr" if rate else "unknown"


def _money(cost: float | None) -> str:
    return f"${cost:.4f}" if cost is not None else "—"


def _empty(cols: int, message: str) -> str:
    return render("empty_row.html", {"cols": cols, "message": _esc(message)})

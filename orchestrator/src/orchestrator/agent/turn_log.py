"""Records what the model really replied, turn by turn, for people and for ``read_trace``."""

from __future__ import annotations

from typing import Any

from ..store import JobStore
from . import run_totals
from .backends import BackendReply
from .resume import TURNS_USED

MAX_TURNS_KEPT = 50
# Of the reply and of the reasoning, so that a pathological reply cannot bloat the database.
MAX_TEXT_CHARS = 16000


def record_turn(store: JobStore, job_id: str, turn: int, reply: BackendReply,
                *, action: dict[str, Any] | None) -> None:
    """Persist one turn's raw reply + reasoning in ctx.state["trace"].

    The conversation history keeps only canonical actions (see the
    loop in ``runtime.py``), but inspection needs what the model actually
    emitted -- including reasoning and prompt echoes. ``action`` is None for
    a discarded reply. Also updates the turn count and the token totals.
    """
    entry = {
        "turn": turn,
        "reasoning": (reply.reasoning or "")[:MAX_TEXT_CHARS],
        "reply": reply.content[:MAX_TEXT_CHARS],
        "action": action,
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
    }
    if len(reply.content) > MAX_TEXT_CHARS:
        entry["reply_truncated"] = True
    ctx = store.get_ml_context(job_id)
    trace = list(ctx.state.get("trace", []))
    trace.append(entry)
    ctx.state["trace"] = trace[-MAX_TURNS_KEPT:]
    ctx.state[TURNS_USED] = turn
    run_totals.add(ctx.state, reply.prompt_tokens, reply.completion_tokens)
    if reply.prompt_tokens is not None:
        # Latest real context size, for the dashboard's Agents table.
        ctx.state["context_tokens"] = reply.prompt_tokens
    store.set_ml_context(job_id, ctx)

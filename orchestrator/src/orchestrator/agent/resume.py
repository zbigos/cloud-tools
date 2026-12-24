"""Picking up an agent where an earlier daemon, or an earlier run, left it.

Every turn is saved in three steps: the model's action, its execution, the result. A
daemon can die between any two, so a new run first makes the conversation consistent.
The turn count is saved too: a restart must not hand out ``max_turns`` again.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from ..ml import ChatMessage, MLContext
from ..schema import Job
from ..store import JobStore

TURNS_USED = "turns_used"
TURNS_FORGIVEN = "turns_forgiven"  # of those used, how many no longer count towards max_turns
RESUMED_AT = "resumed_at"


def grant_new_turns(store: JobStore, job_id: str) -> None:
    """The operator asked for the job to go on: count ``max_turns`` from here."""
    ctx = store.get_ml_context(job_id)
    ctx.state[TURNS_FORGIVEN] = turns_used(ctx)
    ctx.state[RESUMED_AT] = datetime.now(timezone.utc).isoformat()
    store.set_ml_context(job_id, ctx)


def turns_used(ctx: MLContext) -> int:
    """Every model turn of the job so far, over all its runs. Discarded replies count too."""
    if TURNS_USED in ctx.state:
        return int(ctx.state[TURNS_USED])
    trace = ctx.state.get("trace") or [{}]  # contexts from before the count was kept
    return int(trace[-1].get("turn") or 0)


def _action(message: ChatMessage) -> dict[str, Any]:
    try:
        action = json.loads(message.content)
    except ValueError:
        return {}
    return action if isinstance(action, dict) else {}


class AgentSession:
    """One run of an agent job, from a start or resume until it ends or is cancelled."""

    def __init__(self, store: JobStore, job_id: str) -> None:
        self._store = store
        self._job_id = job_id
        ctx = store.get_ml_context(job_id)
        self.turn = turns_used(ctx)
        self._forgiven = int(ctx.state.get(TURNS_FORGIVEN, 0))
        self._resumed_at = ctx.state.get(RESUMED_AT)
        self.final: str | None = None  # the agent had finished, only the job wasn't marked yet
        self._repair(ctx)

    @property
    def turns_counted(self) -> int:
        """The turns that count towards ``max_turns``: those since the operator last resumed the job."""
        return self.turn - self._forgiven

    def is_over(self, job: Job) -> bool:
        """Cancelled or otherwise ended, or ended and resumed: then another run takes over."""
        return job.is_terminal or self._store.get_ml_context(self._job_id).state.get(RESUMED_AT) != self._resumed_at

    def _repair(self, ctx: MLContext) -> None:
        last = ctx.messages[-1] if ctx.messages else None
        if last is None or last.role != "assistant":
            return
        action = _action(last)
        if "final" in action:
            if ctx.summary != str(action["final"]):  # else it did finish, and was resumed since
                self.final = str(action["final"])
            return
        if "tool" in action:
            result: dict[str, Any] = {"error": (
                "interrupted: the orchestrator restarted during this call. It may or may not have taken "
                "effect. Check before you repeat it.")}
            if children := self._store.children(self._job_id):
                result["jobs_you_started"] = [
                    {"job_id": c.id, "name": c.name, "status": c.status.value} for c in children[-20:]]
            name, content = str(action["tool"]), json.dumps(result, ensure_ascii=False)
        else:
            name, content = "parse", "error: your last reply was discarded. Reply with one JSON action."
        self._store.append_message(self._job_id, ChatMessage("tool", content, name=name))

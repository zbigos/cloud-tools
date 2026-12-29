"""The ``report_status`` and ``send_message`` tools: how an agent talks to the operator."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ...notifications import Event
from ...schema import JobKind
from .context import ToolContext


def report_status(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Keep the report for the web UI (the last 50 per job), notify, and move the job's progress."""
    message = str(args.get("message", "")).strip()
    if not message:
        return {"error": "report_status requires a non-empty 'message'"}
    progress = args.get("progress_pct")
    job = ctx.job
    context = ctx.store.get_ml_context(job.id)
    reports = list(context.state.get("status_reports", []))
    reports.append({"at": datetime.now(timezone.utc).isoformat(),
                    "turn": len(context.messages), "message": message,
                    "progress_pct": progress})
    context.state["status_reports"] = reports[-50:]
    ctx.store.set_ml_context(job.id, context)
    ctx.router.emit(Event.AGENT_STATUS,
                    f"agent {job.name or job.id}: {message}",
                    job_id=job.id, kind=JobKind.ML,
                    payload={"message": message, "progress_pct": progress})
    if progress is not None:
        try:
            ctx.notify_progress(job.id, float(progress))
        except Exception as e:  # a bad progress value must not kill the turn
            return {"error": f"invalid progress_pct: {e}"}
    return {"ok": True, "recorded": len(reports)}


def send_message(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Notify the operator. ``to`` is only a label: every subscriber to agent messages gets it."""
    message = str(args.get("message", "")).strip()
    if not message:
        return {"error": "send_message requires a non-empty 'message'"}
    to = str(args.get("to", "operator"))
    ctx.router.emit(Event.AGENT_MESSAGE,
                    f"agent {ctx.job.name or ctx.job.id} -> {to}: {message}",
                    job_id=ctx.job.id, kind=JobKind.ML,
                    payload={"to": to, "message": message})
    return {"ok": True, "to": to}

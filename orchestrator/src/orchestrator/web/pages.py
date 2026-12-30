"""The HTML pages. Markup lives in ``templates/*.html``; this module fills it in."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from ..catalog import MODELS
from .formatting import (_age, _bar, _elapsed, _empty, _esc, _fmt_context, _fmt_dt, _money, _pretty,
                         _rate)
from ..heartbeat import HeartbeatState
from ..ml import MLJobSpec
from ..notifications import Delivery, Event
from ..money.pools import cost_info
from ..schema import JobKind
from .state_view import _external_cost
from .render import render

if TYPE_CHECKING:
    from ..server import OrchestratorApp as App


def _job_row(job: dict[str, Any], *, with_cancel: bool) -> str:
    spec = job.get("spec", {})
    return render("job_row.html", {
        "key": _esc(job["id"]),
        "name": _esc(job.get("name")), "kind": _esc(job["kind"]),
        "detail": _esc(spec.get("model") or spec.get("shape") or ""),
        "status": _esc(job["status"]),
        "target": _esc(job.get("pod_key") or job.get("instance_id") or job.get("note") or "—"),
        "bar": _bar(job.get("progress_pct", 0)),
        "progress_pct": _esc(job.get("progress_pct", 0)),
        "age": _age(job.get("created_at")),
        "cancel_form": render("cancel_form.html", {"job_id": _esc(job["id"])}) if with_cancel else "",
    })


def _scheduler_state(switched_on: bool, heartbeat: HeartbeatState) -> str:
    if heartbeat["stale"]:
        last = heartbeat["last_tick_at"]
        seen = f"last seen {_age(last)} ago" if last else "never seen"
        return f"{'NOT RESPONDING' if switched_on else 'STOPPED'}, {seen}"
    return "RUNNING" if switched_on else "STOPPED"


def render_dashboard(app: App) -> str:
    """``/``: pods, jobs, agents and the controls."""
    state = app.state()
    # One table: orchestrator-managed pods first, then external ones
    # (deduped by instance id in state()), marked (unmanaged).
    now = datetime.now(timezone.utc)
    rows = []
    for p in state["pods"]:
        rows.append(render("pod_row.html", {
            "key": _esc(p["pod_key"]), "pod_key": _esc(p["pod_key"]), "model": _esc(p["model"]),
            "shape": _esc(p["shape"]), "status": _esc(p["status"]),
            "lifetime": _esc(p["lifetime"]), "jobs": f"{p['jobs_live']}/{p['jobs_total']}",
            "instance_id": _esc(p.get("instance_id") or "—"), "age": _age(p.get("created_at")),
            "rate": _rate(p["rate_per_hr"]), "cost": _money(p["cost"]),
            "action": "" if p["status"] == "terminated" else render(
                "terminate_form.html", {"pod_key": _esc(p["pod_key"])}),
        }))
    for p in state["external_pods"]:
        rows.append(render("external_pod_row.html", {
            "key": _esc(p["instance_id"]),
            "instance_id": _esc(p["instance_id"]), "model": _esc(p.get("model") or "—"),
            "shape": _esc(p["shape"]), "status": _esc(p["status"]),
            "age": _age(p.get("created_at")), "rate": _rate(p.get("cost_per_hr")),
            "cost": _money(_external_cost(p.get("created_at"), p.get("cost_per_hr"), now)),
        }))
    pending = "".join(_job_row(j, with_cancel=True) for j in state["pending"]) or _empty(8, "Nothing pending.")
    active = "".join(_job_row(j, with_cancel=True) for j in state["active"]) or _empty(8, "Nothing active.")
    agent_rows = "".join(render("agent_row.html", {
        "key": _esc(j["id"]),
        "name_link": f'<a href="/job/{_esc(j["id"])}">{_esc(j.get("name"))}</a>',
        "model": _esc(j.get("spec", {}).get("model") or "—"),
        "status": _esc(j["status"]), "turns": _esc(j.get("turns", 0)),
        "context": _esc(_fmt_context(j.get("context_tokens", 0),
                                     estimated=j.get("context_estimated", False))),
        "last_report": _esc(j.get("last_report") or "—"),
        "updated_at": _age(j.get("updated_at")),
    }) for j in state["agents"]) or _empty(7, "No ML jobs.")
    finished = "".join(render("finished_row.html", {
        "key": _esc(j["id"]),
        "name": _esc(j.get("name")), "kind": _esc(j["kind"]), "status": _esc(j["status"]),
        "finished_at": _fmt_dt(j.get("finished_at")), "error": _esc(j.get("error") or ""),
    }) for j in state["finished"]) or _empty(5, "Nothing finished yet.")

    model_opts = "".join(render("option.html", {"value": _esc(m), "label": _esc(m)}) for m in MODELS)
    seen_shapes: list[str] = []
    for info in MODELS.values():
        if info.shape not in seen_shapes:
            seen_shapes.append(info.shape)
    shape_opts = "".join(render("option.html", {"value": _esc(s), "label": _esc(s)}) for s in seen_shapes)
    sched, auto = state["scheduler_running"], state["auto_pod_creation"]
    problem = state["heartbeat"]["last_error"]
    return render("dashboard.html", {
        "archive_threshold_h": f"{state['archive_threshold_h']:g}",
        "scheduler_state": _scheduler_state(sched, state["heartbeat"]),
        "error_note": render("note.html", {
            "message": _esc(f"Last scheduler error, {_age(problem['at'])} ago, in {problem['where']}: "
                            f"{problem['error']}")}) if problem else "",
        "auto_state": "ALLOWED" if auto else "DISALLOWED",
        "burn": f"{state['burn_per_hr']:.4g}",
        "sched_start_disabled": "disabled" if sched else "",
        "sched_stop_disabled": "" if sched else "disabled",
        "auto_on_disabled": "disabled" if auto else "",
        "auto_off_disabled": "" if auto else "disabled",
        "dry_run_note": render("note.html", {
            "message": "Dry-run backend: pods receive synthetic instance ids; "
                       "no real instances are created."}) if state["dry_run"] else "",
        "discovery_note": render("note.html", {
            "message": _esc(f"podctl ls failed, so the pods below may be out of date: {state['discovery_error']}")})
            if state["discovery_error"] else "",
        "pod_rows": "".join(rows) or _empty(11, "No pods."),
        "pending_rows": pending, "active_rows": active, "finished_rows": finished,
        "agent_rows": agent_rows,
        "model_opts": model_opts, "shape_opts": shape_opts,
    })


def render_archive(app: App) -> str:
    """Terminal jobs older than the archive threshold (default 24 h)."""
    state = app.state()
    agent_rows = "".join(render("agent_row.html", {
        "key": _esc(j["id"]),
        "name_link": f'<a href="/job/{_esc(j["id"])}">{_esc(j.get("name"))}</a>',
        "model": _esc(j.get("spec", {}).get("model") or "—"),
        "status": _esc(j["status"]), "turns": _esc(j.get("turns", 0)),
        "context": _esc(_fmt_context(j.get("context_tokens", 0),
                                     estimated=j.get("context_estimated", False))),
        "last_report": _esc(j.get("last_report") or "—"),
        "updated_at": _age(j.get("updated_at")),
    }) for j in state["archived_agents"]) or _empty(7, "No archived agents.")
    finished = "".join(render("finished_row.html", {
        "key": _esc(j["id"]),
        "name": _esc(j.get("name")), "kind": _esc(j["kind"]), "status": _esc(j["status"]),
        "finished_at": _fmt_dt(j.get("finished_at")), "error": _esc(j.get("error") or ""),
    }) for j in state["archived"]) or _empty(5, "Nothing archived yet.")
    return render("archive.html", {
        "threshold_h": _esc(f"{state['archive_threshold_h']:g}"),
        "agent_rows": agent_rows, "finished_rows": finished,
    })


def render_ml_job(app: App, job_id: str) -> str:
    """One ML job, inspected: input, trajectory, output.

    Raises ``JobError`` for an unknown id and ``ValueError`` for a non-ML
    job; the handler turns both into a 404 page.
    """
    job = app.store.get_job(job_id)
    spec = job.spec
    if not isinstance(spec, MLJobSpec):
        raise ValueError(f"job {job_id} is a {job.kind.value} job, not an ML job")
    ctx = app.store.get_ml_context(job_id)
    message_rows = "".join(render("message_row.html", {
        "index": i + 1, "role": _esc(m.role),
        "tool_name": f" ({_esc(m.name)})" if m.name else "",
        "elapsed": _elapsed(m.created_at, job.created_at),
        "content": _esc(_pretty(m.content)),
    }) for i, m in enumerate(ctx.messages)) or _empty(4, "No messages yet.")
    report_rows = "".join(render("report_row.html", {
        "at": _age(r.get("at")), "progress_pct": _esc(r.get("progress_pct") or "—"),
        "message": _esc(r.get("message", "")),
    }) for r in ctx.state.get("status_reports", [])) or _empty(3, "No status reports yet.")
    trace_rows = "".join(render("trace_row.html", {
        "turn": _esc(e.get("turn")),
        "action": _esc(json.dumps(e.get("action"), ensure_ascii=False)
                       if e.get("action") is not None else "— (discarded)"),
        "reasoning": _esc(e.get("reasoning") or "—"),
        "reply": _esc(_pretty(e.get("reply") or "")),
    }) for e in ctx.state.get("trace", [])) or _empty(4, "No trace recorded yet.")
    children = [j for j in app.store.list_jobs() if j.parent_job_id == job_id]
    child_rows = "".join(render("child_row.html", {
        "key": _esc(j.id),
        "name": _esc(j.name), "kind": _esc(j.kind.value), "status": _esc(j.status.value),
        "progress_pct": _esc(j.progress_pct), "instance_id": _esc(j.instance_id or "—"),
        "error": _esc(j.error or ""),
    }) for j in children) or _empty(6, "No child jobs.")
    budget = cost_info(app.store, job).get("budget")
    workspace = (f"{app.agent_runtime.agents_root / job_id / 'workspace'}"
                 if app.agent_runtime else "— (no agent runtime configured)")
    return render("ml_job.html", {
        "id": _esc(job.id), "id_short": _esc(job.id[:8]), "name": _esc(job.name),
        "status": _esc(job.status.value), "model": _esc(spec.model),
        "pod_key": _esc(job.pod_key or "—"), "instance_id": _esc(job.instance_id or "—"),
        "owner_id": _esc(job.owner_id), "created_at": _fmt_dt(job.created_at),
        "updated_at": _fmt_dt(job.updated_at), "bar": _bar(job.progress_pct),
        "progress_pct": _esc(job.progress_pct),
        "prompt": _esc(spec.prompt), "system_prompt": _esc(spec.system_prompt or "—"),
        "max_turns": _esc(spec.max_turns or "—"),
        "budget": _esc(f"${budget['total_usd']:.2f} for CPU pods, ${budget['spent_usd']:.2f} spent, "
                       f"${budget['remaining_usd']:.2f} left") if budget else "—",
        "allowed_tools": _esc(", ".join(spec.allowed_tools) or "all"),
        "inputs": _esc(", ".join(spec.inputs) or "—"), "output_dir": _esc(spec.output_dir or "—"),
        "workspace": _esc(workspace),
        "turn_count": len(ctx.messages), "version": ctx.version,
        "message_rows": message_rows, "trace_rows": trace_rows,
        "trace_count": len(ctx.state.get("trace", [])),
        "summary": _esc(ctx.summary or "—"),
        "report_rows": report_rows, "child_rows": child_rows,
    })


def _deliveries_summary(deliveries: Sequence[Delivery]) -> str:
    if not deliveries:
        return "—"
    parts = []
    for d in deliveries:
        parts.append(f"{_esc(d.get('subscriber', '?'))}:{'ok' if d.get('ok') else 'failed'}")
    return ", ".join(parts)


def render_notifications(app: App) -> str:
    """``/notifications``: what was sent, what wasn't, and the subscribers."""
    all_notifications = app.store.list_notifications(limit=50)
    pending, sent = [], []
    for n in all_notifications:
        row = {"key": _esc(n.id), "created_at": _fmt_dt(n.created_at), "event": _esc(n.event.value),
               "message": _esc(n.message), "job_id": _esc(n.job_id or "—")}
        if n.status == "sent":
            sent.append(render("notification_row.html",
                               {**row, "status": _esc(n.status)}))
        else:
            pending.append(render("pending_row.html", {
                **row, "deliveries": _deliveries_summary(n.deliveries),
                "retry_form": render("retry_form.html", {"notification_id": _esc(n.id)})}))
    subs = []
    for s in app.router.subscribers():
        subs.append(render("subscriber_row.html", {
            "key": _esc(s.id),
            "name": _esc(s.name), "channel": _esc(s.channel.value), "target": _esc(s.target or "—"),
            "events": _esc(", ".join(s.events) or "all"), "kinds": _esc(", ".join(s.kinds) or "both"),
            "min_progress_pct": s.min_progress_pct, "enabled": "yes" if s.enabled else "no",
            "actions": render("subscriber_action.html", {
                "sub_id": _esc(s.id),
                "toggle_value": "off" if s.enabled else "on",
                "toggle_label": "Disable" if s.enabled else "Enable"}),
        }))
    return render("notifications.html", {
        "pending_rows": "".join(pending) or _empty(6, "No pending notifications."),
        "sent_rows": "".join(sent) or _empty(5, "Nothing sent yet."),
        "subscriber_rows": "".join(subs) or _empty(8, "No subscribers yet."),
        "event_checks": "".join(render("checkbox.html", {
            "name": "events", "value": _esc(ev.value), "label": _esc(ev.value)})
            for ev in Event),
        "kind_checks": "".join(render("checkbox.html", {
            "name": "kinds", "value": _esc(k.value), "label": _esc(k.value)})
            for k in JobKind),
    })

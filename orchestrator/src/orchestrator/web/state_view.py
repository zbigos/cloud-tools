"""The dashboard's data, also served as ``/api/state``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from ..catalog import shape_rate_per_hr
from .formatting import _estimate_context_tokens
from ..pods import Pod, PodStatus
from ..schema import JobKind, JobStatus

if TYPE_CHECKING:
    from ..server import OrchestratorApp as App

ACTIVE_STATUSES = (JobStatus.ALLOCATING, JobStatus.PROVISIONING, JobStatus.SETUP,
                   JobStatus.RUNNING, JobStatus.COLLECTING, JobStatus.DESTROYING)


def build_state(app: App) -> dict[str, Any]:
    """What the dashboard and the archive show, as JSON types. Reads every job and conversation each time."""
    now = datetime.now(timezone.utc)
    externals = app.external_pods()
    open_runs = app.ledger.open_runs()
    notes = app.ledger.waiting_notes()
    by_instance = {p.instance_id: p for p in externals}
    pods = []
    for pod in app.store.list_pods():
        # Terminated pods are history, not current state: the dashboard
        # and API show only live pods (the rows stay in the DB).
        if pod.status is PodStatus.TERMINATED:
            continue
        # A pod bound to a live instance is priced from podctl's
        # provider-reported rate and the instance's real start time,
        # not from the catalogue estimate or the adoption time.
        ext = by_instance.get(pod.instance_id or "")
        rate = (ext.cost_per_hr if ext and ext.cost_per_hr is not None
                else shape_rate_per_hr(pod.shape))
        pods.append({**pod.to_dict(), "jobs_live": len(
            [j for j in app.store.jobs_by_pod(pod.pod_key) if not j.is_terminal]),
            "jobs_total": len(app.store.jobs_by_pod(pod.pod_key)),
            "rate_per_hr": rate,
            "cost": _pod_cost(pod, rate, now,
                              started_at=ext.created_at if ext else None)})
    jobs: list[dict[str, Any]] = [{**j.to_dict(), "note": notes.get(j.id)} for j in app.store.list_jobs()]
    # ML jobs with a peek into what the agent is doing: turn count and
    # the latest status report it filed (see agent/).
    agents = []
    for j in jobs:
        if j["kind"] != JobKind.ML.value:
            continue
        ctx = app.store.get_ml_context(j["id"])
        reports = ctx.state.get("status_reports") or []
        # Real prompt size from the server's usage block when the
        # runtime recorded one; estimate only for jobs without one
        # (scripted backends, pre-usage runs).
        agents.append({**j, "turns": len(ctx.messages),
                       "context_tokens": ctx.state.get("context_tokens")
                       or _estimate_context_tokens(ctx),
                       "context_estimated": "context_tokens" not in ctx.state,
                       "last_report": reports[-1]["message"] if reports else "—"})
    # Archive split: manually archived jobs (cloudctl archive), and
    # terminal jobs finished longer than the threshold ago, leave the
    # dashboard's Agents / Recently finished tables and live on the
    # /archive page instead. Non-terminal jobs never archive by age.
    cutoff = now - timedelta(hours=app.archive_threshold_h())

    def _archived(j: dict[str, Any]) -> bool:
        if j.get("archived"):
            return True
        if j["status"] not in {"succeeded", "failed", "cancelled"}:
            return False
        try:
            return datetime.fromisoformat(j["updated_at"]) < cutoff
        except (KeyError, TypeError, ValueError):
            return False

    # Managed pods and CPU jobs' pods are in podctl's list too: show each once. A record of a
    # terminated pod or a finished job doesn't hide an instance that is still up.
    managed = {p["instance_id"] for p in pods if p.get("instance_id")}
    cpu_pods = {r.instance_id for r in open_runs if r.instance_id}
    unmanaged = [p for p in externals if p.instance_id not in managed]
    listed = {p.instance_id for p in unmanaged}
    burn = (sum(p["rate_per_hr"] or 0 for p in pods if p["status"] in ("provisioning", "running"))
            + sum(p.cost_per_hr or 0 for p in unmanaged if p.status in ("pending", "running"))
            + sum(r.rate_per_hr or 0 for r in open_runs if r.instance_id and r.instance_id not in listed))
    finished = [j for j in jobs if j["status"] in {"succeeded", "failed", "cancelled"}]
    return {
        "scheduler_running": app.scheduler_running(),
        "heartbeat": app.heartbeat.state(),
        "auto_pod_creation": app.auto_pod_creation(),
        "archive_threshold_h": app.archive_threshold_h(),
        "dry_run": app.dry_run,
        "pods": pods,
        "external_pods": [p.to_dict() for p in unmanaged if p.instance_id not in cpu_pods],
        "discovery_error": app.listing.error,
        "pending": [j for j in jobs if j["status"] == JobStatus.QUEUED.value
                    and not _archived(j)],
        "active": [j for j in jobs if j["status"] in {s.value for s in ACTIVE_STATUSES}
                   and not _archived(j)],
        "finished": [j for j in finished if not _archived(j)][-20:],
        "archived": [j for j in finished if _archived(j)][-100:],
        "agents": [j for j in agents if not _archived(j)][-20:],
        "archived_agents": [j for j in agents if _archived(j)][-100:],
        "burn_per_hr": burn,
        "notifications": [n.to_dict() for n in app.store.list_notifications(limit=15)],
        "subscribers": [s.to_dict() for s in app.router.subscribers()],
    }


def _pod_cost(pod: Pod, rate: float | None, now: datetime,
              started_at: datetime | None = None) -> float | None:
    if rate is None:
        return None
    end = pod.terminated_at or now
    start = started_at or pod.created_at
    return round(rate * max(0.0, (end - start).total_seconds()) / 3600, 4)


def _external_cost(created_at: Any, rate: float | None, now: datetime) -> float | None:
    if rate is None or not created_at:
        return None
    try:
        start = datetime.fromisoformat(created_at)
    except (TypeError, ValueError):
        return None
    return round(rate * max(0.0, (now - start).total_seconds()) / 3600, 4)

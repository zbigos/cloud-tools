"""SQLite persistence for jobs, artifacts, and ML-job context.

One :class:`JobStore` per database file; every method opens its own
connection (WAL mode, foreign keys on), so concurrent readers don't need
shared state. The database file is *data, not code*: it lives outside the
repo by default (``$ORCHESTRATOR_DB``, else
``$XDG_DATA_HOME/orchestrator/jobs.db``, else
``~/.local/share/orchestrator/jobs.db``) and ``*.db`` / ``*.sqlite*`` are
git-ignored. Pass an explicit path (e.g. a ``tmp_path`` in tests) to use
it anywhere else.

DDL and versioning live in :mod:`orchestrator.store.db_schema`; :meth:`JobStore.__init__`
creates all tables idempotently via ``init_db``.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from ..cpu import CPUJobSpec
from .db_schema import init_db
from ..ml import ChatMessage, MLContext, MLJobSpec
from ..pods import POD_TRANSITIONS, Pod, PodSpec, PodStatus
from ..schema import (
    ALLOWED_TRANSITIONS,
    TERMINAL_STATUSES,
    ArtifactKind,
    Job,
    JobKind,
    JobStatus,
    spec_from_dict,
)


class JobError(Exception):
    """Base class for store errors."""


class JobNotFoundError(JobError):
    pass


class ArtifactNotFoundError(JobError):
    pass


class InvalidTransitionError(JobError, ValueError):
    pass


def default_db_path() -> Path:
    if p := os.environ.get("ORCHESTRATOR_DB"):
        return Path(p).expanduser()
    base = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(base).expanduser() / "orchestrator" / "jobs.db"


@dataclass
class Artifact:
    """An input, output, or log belonging to a job.

    ``path`` is a host path (after download); ``remote_path`` is the path on
    the instance. At least one of the two is required.
    """
    id: str
    job_id: str
    kind: ArtifactKind
    name: str
    created_at: datetime
    path: str | None = None
    remote_path: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    media_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("artifact name must be non-empty")
        if not self.path and not self.remote_path:
            raise ValueError("artifact needs a host `path` or a `remote_path`")
        if self.size_bytes is not None and self.size_bytes < 0:
            raise ValueError(f"size_bytes must be >= 0, got {self.size_bytes!r}")

    def to_dict(self) -> dict:
        from ..schema import _jsonable
        return _jsonable(self)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def _parse(ts: str | None) -> datetime | None:
    return datetime.fromisoformat(ts) if ts else None


class JobStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path).expanduser() if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            init_db(conn)

    # -- plumbing -----------------------------------------------------------
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            # WAL + NORMAL survives a killed process; only a power cut can lose the last commits.
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA busy_timeout = 30000")
            yield conn
        finally:
            conn.close()

    def schema_version(self) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        return row[0] if row else "0"

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO meta(key, value) VALUES(?, ?) "
                         "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
            conn.commit()

    def list_settings(self) -> dict[str, str]:
        with self._connect() as conn:
            return {row["key"]: row["value"]
                    for row in conn.execute("SELECT key, value FROM meta ORDER BY key")}

    # -- notifications ---------------------------------------------------------
    def record_notification(self, notification: Any) -> None:
        """Persist a notification (see ``orchestrator.notifications``)."""
        from ..notifications import Notification
        if not isinstance(notification, Notification):
            raise TypeError(f"expected Notification, got {type(notification).__name__}")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO notifications(id, job_id, event, message, payload_json, status, "
                "deliveries_json, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                (notification.id, notification.job_id, notification.event.value,
                 notification.message, json.dumps(notification.payload), notification.status,
                 json.dumps(list(notification.deliveries)), _iso(notification.created_at)))
            conn.commit()

    def update_notification(self, notification: Any) -> None:
        """Settle a notification's status/deliveries after delivery attempts."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE notifications SET status=?, deliveries_json=? WHERE id=?",
                (notification.status, json.dumps(list(notification.deliveries)), notification.id))
            conn.commit()

    def list_notifications(self, *, job_id: str | None = None, event: Any | None = None,
                           limit: int | None = None) -> list[Any]:
        """Newest first. ``event`` is an ``Event`` member or its value."""
        from ..notifications import Event, Notification
        where, params = [], []
        if job_id is not None:
            where.append("job_id = ?"); params.append(job_id)
        if event is not None:
            where.append("event = ?"); params.append(event.value if isinstance(event, Event) else event)
        sql = "SELECT * FROM notifications" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += " ORDER BY created_at DESC, id" + (f" LIMIT {int(limit)}" if limit else "")
        with self._connect() as conn:
            return [Notification(
                id=row["id"], job_id=row["job_id"], event=Event(row["event"]),
                message=row["message"], created_at=_parse(row["created_at"]),
                payload=json.loads(row["payload_json"] or "{}"),
                status=row["status"] if "status" in row.keys() else "pending",
                deliveries=tuple(json.loads(row["deliveries_json"] or "[]"))
                if "deliveries_json" in row.keys() else ())
                for row in conn.execute(sql, params)]

    def _job_from_row(self, row: sqlite3.Row) -> Job:
        kind = JobKind(row["kind"])
        return Job(
            id=row["id"], kind=kind, status=JobStatus(row["status"]),
            owner_id=row["owner_id"],
            spec=spec_from_dict(kind, json.loads(row["spec_json"])),
            created_at=_parse(row["created_at"]), updated_at=_parse(row["updated_at"]),
            name=row["name"], parent_job_id=row["parent_job_id"], pod_key=row["pod_key"],
            progress_pct=row["progress_pct"], instance_id=row["instance_id"],
            provider=row["provider"], shape=row["shape"], error=row["error"],
            exit_code=row["exit_code"], started_at=_parse(row["started_at"]),
            finished_at=_parse(row["finished_at"]),
            archived=bool(row["archived"]) if "archived" in row.keys() else False,
        )

    # -- jobs ---------------------------------------------------------------
    def create_job(self, spec: CPUJobSpec | MLJobSpec, *, owner_id: str,
                   parent_job_id: str | None = None, name: str | None = None,
                   job_id: str | None = None) -> Job:
        if not owner_id.strip():
            raise ValueError("owner_id must be non-empty")
        kind, now = spec.kind, _now()
        if parent_job_id is not None:
            self.get_job(parent_job_id)  # raises JobNotFoundError for a dangling parent
        job = Job(id=job_id or uuid.uuid4().hex, kind=kind, status=JobStatus.QUEUED,
                  owner_id=owner_id, spec=spec, created_at=now, updated_at=now,
                  name=name or f"{kind.value}-{uuid.uuid4().hex[:8]}",
                  parent_job_id=parent_job_id)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO jobs(id, kind, status, owner_id, parent_job_id, name, spec_json, "
                "progress_pct, created_at, updated_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job.id, kind.value, job.status.value, owner_id, parent_job_id, job.name,
                 spec.to_json(), job.progress_pct, _iso(now), _iso(now)))
            conn.commit()
        if kind is JobKind.ML:
            # Seed the resumable context from the definition (version 1).
            initial = spec.context if isinstance(spec, MLJobSpec) else MLContext.empty()
            self.set_ml_context(job.id, MLContext(job_id=job.id, messages=list(initial.messages),
                                                  summary=initial.summary, state=dict(initial.state)))
        return self.get_job(job.id)

    def get_job(self, job_id: str) -> Job:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobNotFoundError(f"no job {job_id!r}")
        return self._job_from_row(row)

    def list_jobs(self, *, owner_id: str | None = None, parent_job_id: str | None = None,
                  kind: JobKind | None = None, status: JobStatus | None = None,
                  instance_id: str | None = None, pod_key: str | None = None,
                  limit: int | None = None) -> list[Job]:
        where, params = [], []
        if owner_id is not None:
            where.append("owner_id = ?"); params.append(owner_id)
        if parent_job_id is not None:
            where.append("parent_job_id = ?"); params.append(parent_job_id)
        if pod_key is not None:
            where.append("pod_key = ?"); params.append(pod_key)
        if kind is not None:
            where.append("kind = ?"); params.append(kind.value)
        if status is not None:
            where.append("status = ?"); params.append(status.value)
        if instance_id is not None:  # jobs sharing one pod (ML jobs); CPU jobs are 1:1
            where.append("instance_id = ?"); params.append(instance_id)
        sql = "SELECT * FROM jobs" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += " ORDER BY created_at, id" + (f" LIMIT {int(limit)}" if limit else "")
        with self._connect() as conn:
            return [self._job_from_row(r) for r in conn.execute(sql, params)]

    def requeue(self, job_id: str) -> Job:
        """Return a terminal job to ``queued`` so the scheduler re-runs it.

        Intentionally bypasses ``ALLOWED_TRANSITIONS`` (a failed/cancelled
        job has no outgoing edges): the persisted ML context is kept, so
        the agent runtime resumes from its last turn instead of starting
        over. Raises ``ValueError`` for a non-terminal job.
        """
        job = self.get_job(job_id)
        if not job.is_terminal:
            raise ValueError(f"job {job_id} is {job.status.value}, not terminal; "
                             "only terminal jobs can be requeued")
        if job.kind is JobKind.CPU and job.parent_job_id and self.get_job(job.parent_job_id).kind is JobKind.ML:
            raise ValueError(f"job {job_id} was started by an agent and its uploaded files are gone, so it "
                             "can't run again; let the agent start a new one")
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = ?, error = NULL, exit_code = NULL, finished_at = NULL, "
                "updated_at = ?, pod_key = (SELECT pod_key FROM pods WHERE pods.pod_key = jobs.pod_key "
                "AND pods.status != 'terminated') WHERE id = ?",
                (JobStatus.QUEUED.value, _iso(_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

    def set_archived(self, job_ids: list[str], *, archived: bool = True,
                     include_non_terminal: bool = False) -> list[str]:
        """Flag/unflag jobs as manually archived; returns ids actually changed.

        Non-terminal jobs are refused unless ``include_non_terminal`` is
        set (archived jobs are hidden from the dashboard's Pending /
        Active sections too). Nothing is deleted: archived jobs keep
        their contexts and traces and show on the /archive tab.
        """
        if not job_ids:
            return []
        jobs = {j.id: j for j in self.list_jobs()}
        targets = [jobs[jid] for jid in job_ids if jid in jobs]
        if not include_non_terminal:
            targets = [j for j in targets if j.is_terminal]
        ids = [j.id for j in targets if j.archived != archived]
        if not ids:
            return []
        with self._connect() as conn:
            conn.executemany("UPDATE jobs SET archived = ? WHERE id = ?",
                             [(1 if archived else 0, i) for i in ids])
            conn.commit()
        return ids

    def children(self, parent_job_id: str) -> list[Job]:
        return self.list_jobs(parent_job_id=parent_job_id)

    def lineage(self, job_id: str) -> list[Job]:
        """Jobs from the root down to ``job_id`` (inclusive)."""
        chain, seen, current = [], set(), self.get_job(job_id)
        while True:
            if current.id in seen:
                raise JobError(f"cycle in parent chain at {current.id}")
            seen.add(current.id)
            chain.append(current)
            if not current.parent_job_id:
                return list(reversed(chain))
            current = self.get_job(current.parent_job_id)

    def update_status(self, job_id: str, status: JobStatus, *,
                      progress_pct: float | None = None, error: str | None = None,
                      exit_code: int | None = None) -> Job:
        job = self.get_job(job_id)
        if status is not job.status and status not in ALLOWED_TRANSITIONS[job.status]:
            raise InvalidTransitionError(
                f"job {job_id}: cannot move {job.status.value} -> {status.value}")
        if progress_pct is not None and not (0.0 <= progress_pct <= 100.0):
            raise ValueError(f"progress_pct must be 0-100, got {progress_pct!r}")
        now = _now()
        started = job.started_at or (now if status not in (JobStatus.QUEUED, JobStatus.CANCELLED) else None)
        finished = now if status in TERMINAL_STATUSES else job.finished_at
        with self._connect() as conn:
            changed = conn.execute(
                "UPDATE jobs SET status=?, progress_pct=?, error=COALESCE(?, error), "
                "exit_code=COALESCE(?, exit_code), started_at=?, finished_at=?, updated_at=? "
                "WHERE id=? AND status=?",
                (status.value, progress_pct if progress_pct is not None else job.progress_pct, error,
                 exit_code, _iso(started), _iso(finished), _iso(now), job_id, job.status.value)).rowcount
            conn.commit()
        if not changed:  # someone else moved it since we looked, e.g. cancelled it
            raise InvalidTransitionError(f"job {job_id}: no longer {job.status.value}, can't move to {status.value}")
        return self.get_job(job_id)

    def set_progress(self, job_id: str, progress_pct: float) -> Job:
        job = self.get_job(job_id)
        if job.is_terminal:
            raise InvalidTransitionError(f"job {job_id}: {job.status.value} is terminal; progress is locked")
        if not (0.0 <= progress_pct <= 100.0):
            raise ValueError(f"progress_pct must be 0-100, got {progress_pct!r}")
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET progress_pct=?, updated_at=? WHERE id=?",
                         (progress_pct, _iso(_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

    def reopen(self, job_id: str) -> Job:
        """Resume a terminal ML job (e.g. one that hit ``max_turns``).

        ML jobs keep their context and workspace on disk, so a failed run
        can be picked up again: the agent runtime resumes from the saved
        messages instead of starting over. Only ML jobs may be reopened,
        and only from a terminal status; the scheduler relaunches it on
        its next tick.
        """
        job = self.get_job(job_id)
        if job.kind is not JobKind.ML:
            raise ValueError(f"job {job_id} is a {job.kind.value} job; only ML jobs can be reopened")
        if not job.is_terminal:
            raise ValueError(f"job {job_id} is {job.status.value}, not terminal; nothing to reopen")
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET status=?, error=NULL, finished_at=NULL, "
                         "updated_at=? WHERE id=?",
                         (JobStatus.RUNNING.value, _iso(_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

    def change_ml_spec(self, job_id: str, change: Callable[[MLJobSpec], MLJobSpec]) -> Job:
        """Edit an ML job's spec. The daemon re-reads it, so this works on a running job too."""
        job = self.get_job(job_id)
        if not isinstance(job.spec, MLJobSpec):
            raise ValueError(f"job {job_id} is a {job.kind.value} job; only ML jobs have these limits")
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET spec_json=?, updated_at=? WHERE id=?",
                         (change(job.spec).to_json(), _iso(_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

    def set_max_turns(self, job_id: str, max_turns: int | None) -> Job:
        """Change an ML job's turn limit (``None`` = unlimited)."""
        return self.change_ml_spec(job_id, lambda spec: replace(spec, max_turns=max_turns))

    def attach_instance(self, job_id: str, instance_id: str, *,
                        provider: str, shape: str | None = None) -> Job:
        job = self.get_job(job_id)
        if job.kind is JobKind.ML:
            raise ValueError(f"ML job {job_id} runs on a Pod; use assign_pod / attach_pod_instance")
        if not instance_id.strip() or not provider.strip():
            raise ValueError("instance_id and provider must be non-empty")
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET instance_id=?, provider=?, shape=?, updated_at=? WHERE id=?",
                         (instance_id, provider, shape, _iso(_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

    # -- pods (ML jobs only; CPU jobs own their instance directly) ----------
    def create_pod(self, spec: PodSpec, *, owner_id: str) -> Pod:
        """Create a pod, naming it ``"<model>:<n>"`` after how many pods
        for that model already exist. The caller decides the spec (model,
        shape, lifetime, capacity); the store owns the name."""
        if not owner_id.strip():
            raise ValueError("owner_id must be non-empty")
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM pods WHERE model = ?",
                             (spec.model,)).fetchone()[0] + 1
        now = _now()
        pod = Pod(pod_key=f"{spec.model}:{n}", model=spec.model, shape=spec.shape,
                  lifetime=spec.lifetime, lifetime_bound_s=spec.lifetime_bound_s,
                  max_jobs=spec.max_jobs, owner_id=owner_id,
                  status=PodStatus.PROVISIONING, created_at=now, updated_at=now)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO pods(pod_key, model, shape, lifetime, lifetime_bound_s, max_jobs, "
                "owner_id, status, created_at, updated_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (pod.pod_key, pod.model, pod.shape, pod.lifetime.value, pod.lifetime_bound_s,
                 pod.max_jobs, owner_id, pod.status.value, _iso(now), _iso(now)))
            conn.commit()
        return self.get_pod(pod.pod_key)

    def get_pod(self, pod_key: str) -> Pod:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pods WHERE pod_key = ?", (pod_key,)).fetchone()
        if row is None:
            raise JobError(f"no pod {pod_key!r}")
        return self._pod_from_row(row)

    def list_pods(self, *, model: str | None = None, status: PodStatus | None = None) -> list[Pod]:
        where, params = [], []
        if model is not None:
            where.append("model = ?"); params.append(model)
        if status is not None:
            where.append("status = ?"); params.append(status.value)
        sql = "SELECT * FROM pods" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += " ORDER BY created_at, pod_key"
        with self._connect() as conn:
            return [self._pod_from_row(r) for r in conn.execute(sql, params)]

    def waits_for_child(self, job_id: str) -> bool:
        """Does this agent have a live child agent? Then it doesn't count as using the model:
        a child could wait forever for the slot its own parent holds."""
        return any(c.kind is JobKind.ML and not c.is_terminal for c in self.children(job_id))

    def find_pod_for(self, model: str) -> Pod | None:
        """Oldest live pod for ``model`` with a free slot (see ``Pod.max_jobs``), if any."""
        for pod in self.list_pods(model=model):
            if pod.status in (PodStatus.PROVISIONING, PodStatus.RUNNING):
                busy = [j for j in self.jobs_by_pod(pod.pod_key) if not j.is_terminal]
                if sum(not self.waits_for_child(j.id) for j in busy) < pod.max_jobs:
                    return pod
        return None

    def assign_pod(self, job_id: str, pod_key: str) -> Job:
        job = self.get_job(job_id)
        pod = self.get_pod(pod_key)
        if job.kind is not JobKind.ML:
            raise ValueError(f"job {job_id} is a {job.kind.value} job; pods are for ML jobs")
        if pod.model != job.spec.model:  # type: ignore[attr-defined]
            raise ValueError(f"job {job_id} needs model {job.spec.model}, pod {pod_key} serves {pod.model}")  # type: ignore[attr-defined]
        if job.pod_key not in (None, pod_key) and not self.get_pod(job.pod_key).is_terminal:  # type: ignore[arg-type]
            raise ValueError(f"job {job_id} is already on pod {job.pod_key}")
        with self._connect() as conn:
            # Adopted pods already have an instance: the job inherits it,
            # so job rows and pod rows never disagree about the instance.
            conn.execute(
                "UPDATE jobs SET pod_key=?, instance_id=?, provider=?, updated_at=? WHERE id=?",
                (pod_key, pod.instance_id, pod.provider, _iso(_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

    def jobs_by_pod(self, pod_key: str) -> list[Job]:
        return self.list_jobs(pod_key=pod_key)

    def update_pod_status(self, pod_key: str, status: PodStatus) -> Pod:
        pod = self.get_pod(pod_key)
        if status is not pod.status and status not in POD_TRANSITIONS[pod.status]:
            raise InvalidTransitionError(f"pod {pod_key}: cannot move {pod.status.value} -> {status.value}")
        now = _now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE pods SET status=?, terminated_at=?, updated_at=? WHERE pod_key=?",
                (status.value, _iso(now) if status is PodStatus.TERMINATED else None,
                 _iso(now), pod_key))
            conn.commit()
        return self.get_pod(pod_key)

    def attach_pod_instance(self, pod_key: str, instance_id: str, *, provider: str) -> Pod:
        self.get_pod(pod_key)
        if not instance_id.strip() or not provider.strip():
            raise ValueError("instance_id and provider must be non-empty")
        now = _iso(_now())
        with self._connect() as conn:
            conn.execute("UPDATE pods SET instance_id=?, provider=?, updated_at=? WHERE pod_key=?",
                         (instance_id, provider, now, pod_key))
            # Jobs on the pod see the instance too, so list_jobs(instance_id=...) works.
            conn.execute("UPDATE jobs SET instance_id=?, provider=?, updated_at=? WHERE pod_key=?",
                         (instance_id, provider, now, pod_key))
            conn.commit()
        return self.get_pod(pod_key)

    @staticmethod
    def _pod_from_row(row: sqlite3.Row) -> Pod:
        from ..schema import LifetimeMode
        return Pod(
            pod_key=row["pod_key"], model=row["model"], shape=row["shape"],
            lifetime=LifetimeMode(row["lifetime"]), lifetime_bound_s=row["lifetime_bound_s"],
            max_jobs=row["max_jobs"], owner_id=row["owner_id"], status=PodStatus(row["status"]),
            created_at=_parse(row["created_at"]), updated_at=_parse(row["updated_at"]),
            instance_id=row["instance_id"], provider=row["provider"],
            terminated_at=_parse(row["terminated_at"]))

    # -- artifacts ----------------------------------------------------------
    def record_artifact(self, job_id: str, *, kind: ArtifactKind, name: str,
                        path: str | None = None, remote_path: str | None = None,
                        sha256: str | None = None, size_bytes: int | None = None,
                        media_type: str | None = None,
                        metadata: dict[str, Any] | None = None) -> Artifact:
        self.get_job(job_id)
        artifact = Artifact(id=uuid.uuid4().hex, job_id=job_id, kind=kind, name=name,
                            created_at=_now(), path=path, remote_path=remote_path,
                            sha256=sha256, size_bytes=size_bytes, media_type=media_type,
                            metadata=dict(metadata or {}))
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO artifacts(id, job_id, kind, name, path, remote_path, sha256, "
                "size_bytes, media_type, metadata_json, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (artifact.id, job_id, kind.value, name, path, remote_path, sha256, size_bytes,
                 media_type, json.dumps(artifact.metadata), _iso(artifact.created_at)))
            conn.commit()
        return artifact

    def list_artifacts(self, job_id: str, *, kind: ArtifactKind | None = None) -> list[Artifact]:
        sql = "SELECT * FROM artifacts WHERE job_id = ?"
        params: list[Any] = [job_id]
        if kind is not None:
            sql += " AND kind = ?"; params.append(kind.value)
        sql += " ORDER BY created_at, id"
        with self._connect() as conn:
            return [self._artifact_from_row(r) for r in conn.execute(sql, params)]

    def get_artifact(self, artifact_id: str) -> Artifact:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM artifacts WHERE id = ?", (artifact_id,)).fetchone()
        if row is None:
            raise ArtifactNotFoundError(f"no artifact {artifact_id!r}")
        return self._artifact_from_row(row)

    @staticmethod
    def _artifact_from_row(row: sqlite3.Row) -> Artifact:
        return Artifact(
            id=row["id"], job_id=row["job_id"], kind=ArtifactKind(row["kind"]),
            name=row["name"], created_at=_parse(row["created_at"]),
            path=row["path"], remote_path=row["remote_path"], sha256=row["sha256"],
            size_bytes=row["size_bytes"], media_type=row["media_type"],
            metadata=json.loads(row["metadata_json"] or "{}"))

    # -- ML context (resume) --------------------------------------------------
    def get_ml_context(self, job_id: str) -> MLContext:
        job = self.get_job(job_id)
        if job.kind is not JobKind.ML:
            raise ValueError(f"job {job_id} is a {job.kind.value} job; only ML jobs have context")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM ml_contexts WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return MLContext(job_id=job_id)
        return MLContext.from_dict(json.loads(row["context_json"]))

    def set_ml_context(self, job_id: str, context: MLContext) -> MLContext:
        job = self.get_job(job_id)
        if job.kind is not JobKind.ML:
            raise ValueError(f"job {job_id} is a {job.kind.value} job; only ML jobs have context")
        if context.job_id is not None and context.job_id != job_id:
            raise ValueError(f"context belongs to {context.job_id}, not {job_id}")
        with self._connect() as conn:
            row = conn.execute("SELECT version FROM ml_contexts WHERE job_id = ?", (job_id,)).fetchone()
            version = (row["version"] + 1) if row else 1
            stored = MLContext(job_id=job_id, messages=list(context.messages),
                               summary=context.summary, state=dict(context.state), version=version)
            conn.execute(
                "INSERT INTO ml_contexts(job_id, version, context_json, updated_at) VALUES(?, ?, ?, ?) "
                "ON CONFLICT(job_id) DO UPDATE SET version=excluded.version, "
                "context_json=excluded.context_json, updated_at=excluded.updated_at",
                (job_id, version, stored.to_json(), _iso(_now())))
            conn.commit()
        return stored

    def append_message(self, job_id: str, message: ChatMessage) -> MLContext:
        if message.created_at is None:
            message = replace(message, created_at=_iso(_now()))
        context = self.get_ml_context(job_id)
        context.messages.append(message)
        return self.set_ml_context(job_id, context)

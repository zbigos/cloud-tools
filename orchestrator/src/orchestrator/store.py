"""SQLite persistence for jobs, artifacts, and ML-job context.

One :class:`JobStore` per database file; every method opens its own
connection (WAL mode, foreign keys on), so concurrent readers don't need
shared state. The database file is *data, not code*: it lives outside the
repo by default (``$ORCHESTRATOR_DB``, else
``$XDG_DATA_HOME/orchestrator/jobs.db``, else
``~/.local/share/orchestrator/jobs.db``) and ``*.db`` / ``*.sqlite*`` are
git-ignored. Pass an explicit path (e.g. a ``tmp_path`` in tests) to use
it anywhere else.

Schema version is recorded in the ``meta`` table; :meth:`JobStore.__init__`
creates all tables idempotently.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .schema import (
    ALLOWED_TRANSITIONS,
    TERMINAL_STATUSES,
    ArtifactKind,
    ChatMessage,
    CPUJobSpec,
    Job,
    JobKind,
    JobStatus,
    MLContext,
    MLJobSpec,
    spec_from_dict,
)

SCHEMA_VERSION = "1"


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
        from .schema import _jsonable
        return _jsonable(self)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def _parse(ts: str | None) -> datetime | None:
    return datetime.fromisoformat(ts) if ts else None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,
    status        TEXT NOT NULL,
    owner_id      TEXT NOT NULL,
    parent_job_id TEXT REFERENCES jobs(id),
    name          TEXT,
    spec_json     TEXT NOT NULL,
    progress_pct  REAL NOT NULL DEFAULT 0.0,
    instance_id   TEXT,
    provider      TEXT,
    shape         TEXT,
    error         TEXT,
    exit_code     INTEGER,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    started_at    TEXT,
    finished_at   TEXT
);
CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner_id);
CREATE INDEX IF NOT EXISTS jobs_parent ON jobs(parent_job_id);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS jobs_kind ON jobs(kind);
CREATE TABLE IF NOT EXISTS artifacts (
    id          TEXT PRIMARY KEY,
    job_id      TEXT NOT NULL REFERENCES jobs(id),
    kind        TEXT NOT NULL,
    name        TEXT NOT NULL,
    path        TEXT,
    remote_path TEXT,
    sha256      TEXT,
    size_bytes  INTEGER,
    media_type  TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS artifacts_job ON artifacts(job_id);
CREATE TABLE IF NOT EXISTS ml_contexts (
    job_id      TEXT PRIMARY KEY REFERENCES jobs(id),
    version     INTEGER NOT NULL,
    context_json TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
"""


class JobStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path).expanduser() if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
                         (SCHEMA_VERSION,))
            conn.commit()

    # -- plumbing -----------------------------------------------------------
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA busy_timeout = 30000")
            yield conn
        finally:
            conn.close()

    def schema_version(self) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        return row[0] if row else "0"

    def _job_from_row(self, row: sqlite3.Row) -> Job:
        kind = JobKind(row["kind"])
        return Job(
            id=row["id"], kind=kind, status=JobStatus(row["status"]),
            owner_id=row["owner_id"],
            spec=spec_from_dict(kind, json.loads(row["spec_json"])),
            created_at=_parse(row["created_at"]), updated_at=_parse(row["updated_at"]),
            name=row["name"], parent_job_id=row["parent_job_id"],
            progress_pct=row["progress_pct"], instance_id=row["instance_id"],
            provider=row["provider"], shape=row["shape"], error=row["error"],
            exit_code=row["exit_code"], started_at=_parse(row["started_at"]),
            finished_at=_parse(row["finished_at"]),
        )

    # -- jobs ---------------------------------------------------------------
    def create_job(self, spec: CPUJobSpec | MLJobSpec, *, owner_id: str,
                   parent_job_id: str | None = None, name: str | None = None) -> Job:
        if not owner_id.strip():
            raise ValueError("owner_id must be non-empty")
        kind = JobKind.CPU if isinstance(spec, CPUJobSpec) else JobKind.ML
        if parent_job_id is not None:
            self.get_job(parent_job_id)  # raises JobNotFoundError for a dangling parent
        now = _now()
        job = Job(id=uuid.uuid4().hex, kind=kind, status=JobStatus.QUEUED,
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
                  limit: int | None = None) -> list[Job]:
        where, params = [], []
        if owner_id is not None:
            where.append("owner_id = ?"); params.append(owner_id)
        if parent_job_id is not None:
            where.append("parent_job_id = ?"); params.append(parent_job_id)
        if kind is not None:
            where.append("kind = ?"); params.append(kind.value)
        if status is not None:
            where.append("status = ?"); params.append(status.value)
        sql = "SELECT * FROM jobs" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += " ORDER BY created_at, id" + (f" LIMIT {int(limit)}" if limit else "")
        with self._connect() as conn:
            return [self._job_from_row(r) for r in conn.execute(sql, params)]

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
            conn.execute(
                "UPDATE jobs SET status=?, progress_pct=?, error=COALESCE(?, error), "
                "exit_code=COALESCE(?, exit_code), started_at=?, finished_at=?, updated_at=? "
                "WHERE id=?",
                (status.value, progress_pct if progress_pct is not None else job.progress_pct,
                 error, exit_code, _iso(started), _iso(finished), _iso(now), job_id))
            conn.commit()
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

    def attach_instance(self, job_id: str, instance_id: str, *,
                        provider: str, shape: str | None = None) -> Job:
        self.get_job(job_id)
        if not instance_id.strip() or not provider.strip():
            raise ValueError("instance_id and provider must be non-empty")
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET instance_id=?, provider=?, shape=?, updated_at=? WHERE id=?",
                         (instance_id, provider, shape, _iso(_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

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
        context = self.get_ml_context(job_id)
        context.messages.append(message)
        return self.set_ml_context(job_id, context)

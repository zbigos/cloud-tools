""":class:`JobStore`: the whole database as one object.

The SQL is in one class per table (``jobs.py``, ``pods.py``, ...). Each builds on the classes
whose methods it calls, down to :class:`~orchestrator.store.database.Database`, which opens
the connections. What needs more than one of them is here.
"""

from __future__ import annotations

import uuid

from ..cpu import CPUJobSpec
from ..ml import MLContext, MLJobSpec
from ..schema import Job, JobKind, JobStatus
from .artifacts import ArtifactTable
from .contexts import ContextTable
from .database import iso, utc_now
from .job_changes import JobChanges
from .meta import MetaTable
from .notifications import NotificationTable
from .pods import PodTable


class JobStore(JobChanges, PodTable, ContextTable, ArtifactTable, NotificationTable, MetaTable):
    """Everything the daemon, the UI and ``cloudctl`` know. Safe to share between threads."""

    def create_job(self, spec: CPUJobSpec | MLJobSpec, *, owner_id: str,
                   parent_job_id: str | None = None, name: str | None = None,
                   job_id: str | None = None) -> Job:
        """Queue a job. Raises ``JobNotFoundError`` if ``parent_job_id`` doesn't exist.

        An agent job gets its conversation, version 1, from ``spec.context``."""
        if not owner_id.strip():
            raise ValueError("owner_id must be non-empty")
        kind, now = spec.kind, utc_now()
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
                 spec.to_json(), job.progress_pct, iso(now), iso(now)))
            conn.commit()
        if kind is JobKind.ML:
            # Seed the resumable context from the definition (version 1).
            initial = spec.context if isinstance(spec, MLJobSpec) else MLContext.empty()
            self.set_ml_context(job.id, MLContext(job_id=job.id, messages=list(initial.messages),
                                                  summary=initial.summary, state=dict(initial.state)))
        return self.get_job(job.id)

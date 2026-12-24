"""The ``ml_contexts`` table: the conversation of each agent job, from which it resumes."""

from __future__ import annotations

import json
from dataclasses import replace

from ..ml import ChatMessage, MLContext
from ..schema import JobKind
from .database import iso, utc_now
from .jobs import JobTable


class ContextTable(JobTable):
    """One conversation per agent job. The methods raise ``ValueError`` for a CPU job."""

    def get_ml_context(self, job_id: str) -> MLContext:
        """The latest conversation, not the one from the spec. Empty if none was ever stored."""
        job = self.get_job(job_id)
        if job.kind is not JobKind.ML:
            raise ValueError(f"job {job_id} is a {job.kind.value} job; only ML jobs have context")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM ml_contexts WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return MLContext(job_id=job_id)
        return MLContext.from_dict(json.loads(row["context_json"]))

    def set_ml_context(self, job_id: str, context: MLContext) -> MLContext:
        """Replace the whole conversation and count its version up. Returns what was stored."""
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
                (job_id, version, stored.to_json(), iso(utc_now())))
            conn.commit()
        return stored

    def append_message(self, job_id: str, message: ChatMessage) -> MLContext:
        """Add a message, stamped with the current time if it has none.

        Reads and rewrites the whole conversation, so a job must have only one writer at a time."""
        if message.created_at is None:
            message = replace(message, created_at=iso(utc_now()))
        context = self.get_ml_context(job_id)
        context.messages.append(message)
        return self.set_ml_context(job_id, context)

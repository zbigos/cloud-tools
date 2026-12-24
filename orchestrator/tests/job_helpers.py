"""Jobs in the state a test needs, without a scheduler."""

import sqlite3
from datetime import datetime, timedelta, timezone

from orchestrator import Job, JobStatus, JobStore, MLJobSpec


def ml_job(store: JobStore, prompt: str = "go", name: str | None = None) -> Job:
    return store.create_job(MLJobSpec(prompt=prompt, model="glimmer-1.5"), owner_id="operator", name=name)


def finish(store: JobStore, job: Job, status: JobStatus = JobStatus.SUCCEEDED, error: str | None = None) -> Job:
    """Take a queued agent job through all states to ``status``."""
    store.update_status(job.id, JobStatus.PROVISIONING)
    store.update_status(job.id, JobStatus.RUNNING)
    return store.update_status(job.id, status, error=error)


def backdate(store: JobStore, job_id: str, hours: float) -> None:
    """Make a job look as if it was last touched ``hours`` ago."""
    conn = sqlite3.connect(store.path)
    conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?",
                 ((datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(), job_id))
    conn.commit()
    conn.close()

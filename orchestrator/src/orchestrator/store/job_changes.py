"""The ``jobs`` table: everything that changes a job once it exists."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from ..ml import MLJobSpec
from ..schema import ALLOWED_TRANSITIONS, TERMINAL_STATUSES, Job, JobKind, JobStatus
from .database import iso, utc_now
from .errors import InvalidTransitionError
from .jobs import JobTable


class JobChanges(JobTable):
    """Each method writes in one transaction. Most return the job as it is afterwards."""

    def update_status(self, job_id: str, status: JobStatus, *,
                      progress_pct: float | None = None, error: str | None = None,
                      exit_code: int | None = None) -> Job:
        """Move a job along ``ALLOWED_TRANSITIONS``; ``None`` leaves a field as it is.

        Raises ``InvalidTransitionError`` if the move isn't allowed, or if the job was moved by someone else
        between reading and writing it. The daemon calls this only through ``OrchestratorApp._transition``,
        which also tells subscribers."""
        job = self.get_job(job_id)
        if status is not job.status and status not in ALLOWED_TRANSITIONS[job.status]:
            raise InvalidTransitionError(
                f"job {job_id}: cannot move {job.status.value} -> {status.value}")
        if progress_pct is not None and not (0.0 <= progress_pct <= 100.0):
            raise ValueError(f"progress_pct must be 0-100, got {progress_pct!r}")
        now = utc_now()
        started = job.started_at or (now if status not in (JobStatus.QUEUED, JobStatus.CANCELLED) else None)
        finished = now if status in TERMINAL_STATUSES else job.finished_at
        with self._connect() as conn:
            changed = conn.execute(
                "UPDATE jobs SET status=?, progress_pct=?, error=COALESCE(?, error), "
                "exit_code=COALESCE(?, exit_code), started_at=?, finished_at=?, updated_at=? "
                "WHERE id=? AND status=?",
                (status.value, progress_pct if progress_pct is not None else job.progress_pct, error,
                 exit_code, iso(started), iso(finished), iso(now), job_id, job.status.value)).rowcount
            conn.commit()
        if not changed:  # someone else moved it since we looked, e.g. cancelled it
            raise InvalidTransitionError(f"job {job_id}: no longer {job.status.value}, can't move to {status.value}")
        return self.get_job(job_id)

    def set_progress(self, job_id: str, progress_pct: float) -> Job:
        """Raises ``InvalidTransitionError`` once the job is over, ``ValueError`` outside 0-100."""
        job = self.get_job(job_id)
        if job.is_terminal:
            raise InvalidTransitionError(f"job {job_id}: {job.status.value} is terminal; progress is locked")
        if not (0.0 <= progress_pct <= 100.0):
            raise ValueError(f"progress_pct must be 0-100, got {progress_pct!r}")
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET progress_pct=?, updated_at=? WHERE id=?",
                         (progress_pct, iso(utc_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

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
                (JobStatus.QUEUED.value, iso(utc_now()), job_id))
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
                         (JobStatus.RUNNING.value, iso(utc_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

    def change_ml_spec(self, job_id: str, change: Callable[[MLJobSpec], MLJobSpec]) -> Job:
        """Edit an ML job's spec. The daemon re-reads it, so this works on a running job too."""
        job = self.get_job(job_id)
        if not isinstance(job.spec, MLJobSpec):
            raise ValueError(f"job {job_id} is a {job.kind.value} job; only ML jobs have these limits")
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET spec_json=?, updated_at=? WHERE id=?",
                         (change(job.spec).to_json(), iso(utc_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

    def set_max_turns(self, job_id: str, max_turns: int | None) -> Job:
        """Change an ML job's turn limit (``None`` = unlimited)."""
        return self.change_ml_spec(job_id, lambda spec: replace(spec, max_turns=max_turns))

    def attach_instance(self, job_id: str, instance_id: str, *,
                        provider: str, shape: str | None = None) -> Job:
        """Record the instance a CPU job runs on. Raises ``ValueError`` for an agent job."""
        job = self.get_job(job_id)
        if job.kind is JobKind.ML:
            raise ValueError(f"ML job {job_id} runs on a Pod; use assign_pod / attach_pod_instance")
        if not instance_id.strip() or not provider.strip():
            raise ValueError("instance_id and provider must be non-empty")
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET instance_id=?, provider=?, shape=?, updated_at=? WHERE id=?",
                         (instance_id, provider, shape, iso(utc_now()), job_id))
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

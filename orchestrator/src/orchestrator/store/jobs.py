"""The ``jobs`` table: finding jobs and walking the tree of parents and children."""

from __future__ import annotations

import json
import sqlite3

from ..schema import Job, JobKind, JobStatus, spec_from_dict
from .database import Database, parse_time, parse_time_or_none
from .errors import JobError, JobNotFoundError


class JobTable(Database):
    """Reads only. Changes are in ``job_changes.py``, creation in ``job_store.py``."""

    def _job_from_row(self, row: sqlite3.Row) -> Job:
        kind = JobKind(row["kind"])
        return Job(
            id=row["id"], kind=kind, status=JobStatus(row["status"]),
            owner_id=row["owner_id"],
            spec=spec_from_dict(kind, json.loads(row["spec_json"])),
            created_at=parse_time(row["created_at"]), updated_at=parse_time(row["updated_at"]),
            name=row["name"], parent_job_id=row["parent_job_id"], pod_key=row["pod_key"],
            progress_pct=row["progress_pct"], instance_id=row["instance_id"],
            provider=row["provider"], shape=row["shape"], error=row["error"],
            exit_code=row["exit_code"], started_at=parse_time_or_none(row["started_at"]),
            finished_at=parse_time_or_none(row["finished_at"]),
            archived=bool(row["archived"]) if "archived" in row.keys() else False,
        )

    def get_job(self, job_id: str) -> Job:
        """Raises ``JobNotFoundError`` for an unknown id."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobNotFoundError(f"no job {job_id!r}")
        return self._job_from_row(row)

    def list_jobs(self, *, owner_id: str | None = None, parent_job_id: str | None = None,
                  kind: JobKind | None = None, status: JobStatus | None = None,
                  instance_id: str | None = None, pod_key: str | None = None,
                  limit: int | None = None) -> list[Job]:
        """The jobs that match every given filter, oldest first."""
        where: list[str] = []
        params: list[str] = []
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

    def jobs_by_pod(self, pod_key: str) -> list[Job]:
        """The agent jobs assigned to a serving pod, finished ones included."""
        return self.list_jobs(pod_key=pod_key)

    def children(self, parent_job_id: str) -> list[Job]:
        """Direct children only, oldest first."""
        return self.list_jobs(parent_job_id=parent_job_id)

    def lineage(self, job_id: str) -> list[Job]:
        """Jobs from the root down to ``job_id`` (inclusive)."""
        chain: list[Job] = []
        seen: set[str] = set()
        current = self.get_job(job_id)
        while True:
            if current.id in seen:
                raise JobError(f"cycle in parent chain at {current.id}")
            seen.add(current.id)
            chain.append(current)
            if not current.parent_job_id:
                return list(reversed(chain))
            current = self.get_job(current.parent_job_id)

    def waits_for_child(self, job_id: str) -> bool:
        """Does this agent have a live child agent? Then it doesn't count as using the model:
        a child could wait forever for the slot its own parent holds."""
        return any(c.kind is JobKind.ML and not c.is_terminal for c in self.children(job_id))

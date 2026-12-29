"""The ``pods`` table, and which agent job is on which pod.

Only for the pods that serve models. A CPU job owns its instance directly.
"""

from __future__ import annotations

import sqlite3

from ..ml import MLJobSpec
from ..pods import POD_TRANSITIONS, Pod, PodSpec, PodStatus
from ..schema import Job, LifetimeMode
from .database import iso, parse_time, parse_time_or_none, utc_now
from .errors import InvalidTransitionError, JobError
from .jobs import JobTable


class PodTable(JobTable):
    """Serving pods. An unknown ``pod_key`` raises ``JobError``."""

    def create_pod(self, spec: PodSpec, *, owner_id: str) -> Pod:
        """Create a pod, naming it ``"<model>:<n>"`` after how many pods
        for that model already exist. The caller decides the spec (model,
        shape, lifetime, capacity); the store owns the name."""
        if not owner_id.strip():
            raise ValueError("owner_id must be non-empty")
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM pods WHERE model = ?",
                             (spec.model,)).fetchone()[0] + 1
        now = utc_now()
        pod = Pod(pod_key=f"{spec.model}:{n}", model=spec.model, shape=spec.shape,
                  lifetime=spec.lifetime, lifetime_bound_s=spec.lifetime_bound_s,
                  max_jobs=spec.max_jobs, owner_id=owner_id,
                  status=PodStatus.PROVISIONING, created_at=now, updated_at=now)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO pods(pod_key, model, shape, lifetime, lifetime_bound_s, max_jobs, "
                "owner_id, status, created_at, updated_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (pod.pod_key, pod.model, pod.shape, pod.lifetime.value, pod.lifetime_bound_s,
                 pod.max_jobs, owner_id, pod.status.value, iso(now), iso(now)))
            conn.commit()
        return self.get_pod(pod.pod_key)

    def get_pod(self, pod_key: str) -> Pod:
        """Raises ``JobError`` for an unknown key."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pods WHERE pod_key = ?", (pod_key,)).fetchone()
        if row is None:
            raise JobError(f"no pod {pod_key!r}")
        return self._pod_from_row(row)

    def list_pods(self, *, model: str | None = None, status: PodStatus | None = None) -> list[Pod]:
        """Oldest first, terminated ones included."""
        where: list[str] = []
        params: list[str] = []
        if model is not None:
            where.append("model = ?"); params.append(model)
        if status is not None:
            where.append("status = ?"); params.append(status.value)
        sql = "SELECT * FROM pods" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += " ORDER BY created_at, pod_key"
        with self._connect() as conn:
            return [self._pod_from_row(r) for r in conn.execute(sql, params)]

    def find_pod_for(self, model: str) -> Pod | None:
        """Oldest live pod for ``model`` with a free slot (see ``Pod.max_jobs``), if any."""
        for pod in self.list_pods(model=model):
            if pod.status in (PodStatus.PROVISIONING, PodStatus.RUNNING):
                busy = [j for j in self.jobs_by_pod(pod.pod_key) if not j.is_terminal]
                if sum(not self.waits_for_child(j.id) for j in busy) < pod.max_jobs:
                    return pod
        return None

    def assign_pod(self, job_id: str, pod_key: str) -> Job:
        """Put an agent job on a pod. Doesn't check for a free slot; :meth:`find_pod_for` does.

        Raises ``ValueError`` if the pod serves another model, or the job is on another live pod."""
        job = self.get_job(job_id)
        pod = self.get_pod(pod_key)
        if not isinstance(job.spec, MLJobSpec):
            raise ValueError(f"job {job_id} is a {job.kind.value} job; pods are for ML jobs")
        if pod.model != job.spec.model:
            raise ValueError(f"job {job_id} needs model {job.spec.model}, pod {pod_key} serves {pod.model}")
        if job.pod_key is not None and job.pod_key != pod_key and not self.get_pod(job.pod_key).is_terminal:
            raise ValueError(f"job {job_id} is already on pod {job.pod_key}")
        with self._connect() as conn:
            # Adopted pods already have an instance: the job inherits it,
            # so job rows and pod rows never disagree about the instance.
            conn.execute(
                "UPDATE jobs SET pod_key=?, instance_id=?, provider=?, updated_at=? WHERE id=?",
                (pod_key, pod.instance_id, pod.provider, iso(utc_now()), job_id))
            conn.commit()
        return self.get_job(job_id)

    def update_pod_status(self, pod_key: str, status: PodStatus) -> Pod:
        """Raises ``InvalidTransitionError`` unless ``POD_TRANSITIONS`` allows it."""
        pod = self.get_pod(pod_key)
        if status is not pod.status and status not in POD_TRANSITIONS[pod.status]:
            raise InvalidTransitionError(f"pod {pod_key}: cannot move {pod.status.value} -> {status.value}")
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE pods SET status=?, terminated_at=?, updated_at=? WHERE pod_key=?",
                (status.value, iso(now) if status is PodStatus.TERMINATED else None,
                 iso(now), pod_key))
            conn.commit()
        return self.get_pod(pod_key)

    def attach_pod_instance(self, pod_key: str, instance_id: str, *, provider: str) -> Pod:
        """Record the instance behind a pod, on the pod and on its jobs."""
        self.get_pod(pod_key)
        if not instance_id.strip() or not provider.strip():
            raise ValueError("instance_id and provider must be non-empty")
        now = iso(utc_now())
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
        return Pod(
            pod_key=row["pod_key"], model=row["model"], shape=row["shape"],
            lifetime=LifetimeMode(row["lifetime"]), lifetime_bound_s=row["lifetime_bound_s"],
            max_jobs=row["max_jobs"], owner_id=row["owner_id"], status=PodStatus(row["status"]),
            created_at=parse_time(row["created_at"]), updated_at=parse_time(row["updated_at"]),
            instance_id=row["instance_id"], provider=row["provider"],
            terminated_at=parse_time_or_none(row["terminated_at"]))

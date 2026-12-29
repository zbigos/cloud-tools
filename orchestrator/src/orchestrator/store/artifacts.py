"""The ``artifacts`` table: inputs, outputs and logs of jobs."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..schema import ArtifactKind, _jsonable
from .database import iso, parse_time, utc_now
from .errors import ArtifactNotFoundError
from .jobs import JobTable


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

    def to_dict(self) -> dict[str, Any]:
        """The fields as JSON types."""
        data: dict[str, Any] = _jsonable(self)
        return data


class ArtifactTable(JobTable):
    """Records files. Copying and deleting them is up to the caller."""

    def record_artifact(self, job_id: str, *, kind: ArtifactKind, name: str,
                        path: str | None = None, remote_path: str | None = None,
                        sha256: str | None = None, size_bytes: int | None = None,
                        media_type: str | None = None,
                        metadata: dict[str, Any] | None = None) -> Artifact:
        """Raises ``JobNotFoundError``, or ``ValueError`` if there is neither a ``path`` nor a ``remote_path``."""
        self.get_job(job_id)
        artifact = Artifact(id=uuid.uuid4().hex, job_id=job_id, kind=kind, name=name,
                            created_at=utc_now(), path=path, remote_path=remote_path,
                            sha256=sha256, size_bytes=size_bytes, media_type=media_type,
                            metadata=dict(metadata or {}))
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO artifacts(id, job_id, kind, name, path, remote_path, sha256, "
                "size_bytes, media_type, metadata_json, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (artifact.id, job_id, kind.value, name, path, remote_path, sha256, size_bytes,
                 media_type, json.dumps(artifact.metadata), iso(artifact.created_at)))
            conn.commit()
        return artifact

    def list_artifacts(self, job_id: str, *, kind: ArtifactKind | None = None) -> list[Artifact]:
        """Oldest first. Empty for an unknown job."""
        sql = "SELECT * FROM artifacts WHERE job_id = ?"
        params: list[Any] = [job_id]
        if kind is not None:
            sql += " AND kind = ?"; params.append(kind.value)
        sql += " ORDER BY created_at, id"
        with self._connect() as conn:
            return [self._artifact_from_row(r) for r in conn.execute(sql, params)]

    def get_artifact(self, artifact_id: str) -> Artifact:
        """Raises ``ArtifactNotFoundError`` for an unknown id."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM artifacts WHERE id = ?", (artifact_id,)).fetchone()
        if row is None:
            raise ArtifactNotFoundError(f"no artifact {artifact_id!r}")
        return self._artifact_from_row(row)

    @staticmethod
    def _artifact_from_row(row: sqlite3.Row) -> Artifact:
        return Artifact(
            id=row["id"], job_id=row["job_id"], kind=ArtifactKind(row["kind"]),
            name=row["name"], created_at=parse_time(row["created_at"]),
            path=row["path"], remote_path=row["remote_path"], sha256=row["sha256"],
            size_bytes=row["size_bytes"], media_type=row["media_type"],
            metadata=json.loads(row["metadata_json"] or "{}"))

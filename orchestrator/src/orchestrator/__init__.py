"""Orchestrator: job schema and SQLite-backed state store.

For now this is deliberately only the schema + database. The runner
(create -> setup -> runtime -> collect -> destroy, and the ML-agent loop)
comes later and will sit on top of :class:`JobStore`.
"""

from .schema import (
    ALLOWED_TRANSITIONS,
    ArtifactKind,
    ChatMessage,
    CPUJobSpec,
    DownloadSpec,
    Job,
    JobKind,
    JobSpec,
    JobStatus,
    MLContext,
    MLJobSpec,
    TERMINAL_STATUSES,
    spec_from_dict,
)
from .store import (
    SCHEMA_VERSION,
    Artifact,
    ArtifactNotFoundError,
    InvalidTransitionError,
    JobError,
    JobNotFoundError,
    JobStore,
    default_db_path,
)

__all__ = [
    "ALLOWED_TRANSITIONS", "Artifact", "ArtifactKind", "ArtifactNotFoundError",
    "ChatMessage", "CPUJobSpec", "DownloadSpec", "InvalidTransitionError",
    "Job", "JobError", "JobKind", "JobNotFoundError", "JobSpec", "JobStatus",
    "JobStore", "MLContext", "MLJobSpec", "SCHEMA_VERSION", "TERMINAL_STATUSES",
    "default_db_path", "spec_from_dict",
]

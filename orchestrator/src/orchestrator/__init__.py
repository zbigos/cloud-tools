"""Orchestrator: job schema and SQLite-backed state store.

For now this is deliberately only the schema + database. The runner
(create -> setup -> runtime -> collect -> destroy, and the ML-agent loop)
comes later and will sit on top of :class:`JobStore`.

Specs live in their own modules: :mod:`orchestrator.cpu` and
:mod:`orchestrator.ml`, both subclassing the :class:`JobSpec` ABC in
:mod:`orchestrator.schema`.
"""

from .cpu import CPUJobSpec, DownloadSpec
from .db_schema import SCHEMA_VERSION
from .ml import ChatMessage, MLContext, MLJobSpec
from .pods import POD_TRANSITIONS, Pod, PodSpec, PodStatus
from .schema import (
    ALLOWED_TRANSITIONS,
    ArtifactKind,
    Job,
    JobKind,
    JobSpec,
    JobStatus,
    LifetimeMode,
    TERMINAL_STATUSES,
    spec_from_dict,
)
from .store import (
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
    "CPUJobSpec", "ChatMessage", "DownloadSpec", "InvalidTransitionError",
    "Job", "JobError", "JobKind", "JobNotFoundError", "JobSpec", "JobStatus",
    "JobStore", "LifetimeMode", "MLContext", "MLJobSpec", "POD_TRANSITIONS",
    "Pod", "PodSpec", "PodStatus", "SCHEMA_VERSION", "TERMINAL_STATUSES",
    "default_db_path", "spec_from_dict",
]

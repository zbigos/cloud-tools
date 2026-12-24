"""Orchestrator: job schema, SQLite-backed state store, daemon, agent runtime.

Specs live in their own modules: :mod:`orchestrator.cpu` and
:mod:`orchestrator.ml`, both subclassing the :class:`JobSpec` ABC in
:mod:`orchestrator.schema`. The daemon (:mod:`orchestrator.server`) runs
the scheduler + web UI; CPU jobs run via ``podctl run``
(:mod:`orchestrator.cpu_jobs.executor`) and ML jobs via the agent runtime
(:mod:`orchestrator.agent.runtime`) inside sealed sandboxes
(:mod:`orchestrator.agent.sandbox`).
"""

from .agent.backends import HttpChatBackend, ScriptedBackend
from .agent.runtime import AgentRuntime
from .cpu import CPUJobSpec, DownloadSpec
from .agent.sandbox import BwrapSandbox, ExecResult, Sandbox, sandbox_available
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
    "ALLOWED_TRANSITIONS", "AgentRuntime", "Artifact", "ArtifactKind",
    "ArtifactNotFoundError", "BwrapSandbox", "CPUJobSpec", "ChatMessage",
    "DownloadSpec", "ExecResult", "HttpChatBackend", "InvalidTransitionError",
    "Job", "JobError", "JobKind", "JobNotFoundError", "JobSpec", "JobStatus",
    "JobStore", "LifetimeMode", "MLContext", "MLJobSpec", "POD_TRANSITIONS",
    "Pod", "PodSpec", "PodStatus", "SCHEMA_VERSION", "Sandbox",
    "ScriptedBackend", "TERMINAL_STATUSES", "default_db_path",
    "sandbox_available", "spec_from_dict",
]

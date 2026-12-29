"""Job definitions: the schema only, no execution, no I/O.

A :class:`Job` is a stored record. Its ``spec`` is the immutable definition
that was submitted, a :class:`~orchestrator.cpu.CPUJobSpec` or an
:class:`~orchestrator.ml.MLJobSpec`, both subclasses of the :class:`JobSpec`
ABC. Specs and jobs round-trip through JSON (see ``to_dict`` / ``from_dict``);
the store persists specs as JSON.

Lifecycle (enforced by :data:`ALLOWED_TRANSITIONS`, checked in the store)::

    queued -> allocating -> provisioning -> setup -> running -> collecting
                        -> destroying -> succeeded
    allocating -> queued            (no capacity: wait and try again)
    any of these -> failed | cancelled
    running -> succeeded            (ML jobs, no collect step)

``progress_pct`` is 0-100 throughout; terminal jobs are
``succeeded`` / ``failed`` / ``cancelled`` and cannot leave them.

Ownership: ``owner_id`` is the ultimate principal (e.g. ``"user:zbign"``);
``parent_job_id`` is the immediate spawner, so an ML job that spawns CPU
jobs records them with ``parent_job_id=<ml job id>`` and the same
``owner_id``. The store exposes ``children`` / ``lineage`` for the tree.
"""

from __future__ import annotations

import enum
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Protocol, Self, TypeVar

# ---------------------------------------------------------------- enums ----

class JobKind(str, enum.Enum):
    """CPU: a command on its own pod. ML: an agent in a local sandbox, talking to a model."""

    CPU = "cpu"
    ML = "ml"


class JobStatus(str, enum.Enum):
    """Where a job is. :data:`ALLOWED_TRANSITIONS` says what may follow."""

    QUEUED = "queued"
    ALLOCATING = "allocating"  # CPU: no instance yet; requesting capacity (may retry)
    PROVISIONING = "provisioning"  # CPU: instance exists, booting / uploading
    SETUP = "setup"            # CPU: configure + verify before the runtime command
    RUNNING = "running"        # CPU: runtime command; ML: agent working
    COLLECTING = "collecting"  # CPU: downloading downloads / logs
    DESTROYING = "destroying"  # CPU: destroying the (1 job = 1 instance) pod
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATUSES: frozenset[JobStatus] = frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED})

ALLOWED_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.ALLOCATING, JobStatus.PROVISIONING, JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.ALLOCATING: frozenset({JobStatus.QUEUED, JobStatus.PROVISIONING, JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.PROVISIONING: frozenset({JobStatus.SETUP, JobStatus.RUNNING, JobStatus.DESTROYING,
                                      JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.SETUP: frozenset({JobStatus.RUNNING, JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.RUNNING: frozenset({JobStatus.COLLECTING, JobStatus.DESTROYING, JobStatus.SUCCEEDED,
                                   JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.COLLECTING: frozenset({JobStatus.DESTROYING, JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.DESTROYING: frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.SUCCEEDED: frozenset(),
    JobStatus.FAILED: frozenset(),
    JobStatus.CANCELLED: frozenset(),
}


class ArtifactKind(str, enum.Enum):
    """What a recorded file is to its job."""

    INPUT = "input"
    OUTPUT = "output"
    LOG = "log"


class LifetimeMode(str, enum.Enum):
    """How the job's single pod is terminated.

    TERMINATE_WHEN_DONE: destroy the pod once the job reaches a terminal
        state (after collecting downloads/logs). It still gets a provider deadline
        as a backstop: its share of the agent's budget, or 30 minutes without one.
    TERMINATE_TIME_BOUND: destroy the pod at ``lifetime_bound_s`` after
        provisioning, whatever the job has done; the bound is required.
    NO_TERMINATE: never auto-destroy; the pod stays until an operator
        destroys it. No bound is allowed, and agents can't ask for it.
    """
    TERMINATE_WHEN_DONE = "terminate_when_done"
    TERMINATE_TIME_BOUND = "terminate_time_bound"
    NO_TERMINATE = "no_terminate"


# ------------------------------------------------------------- helpers -----

class _FromDict(Protocol):
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self: ...


_Item = TypeVar("_Item", bound=_FromDict)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, enum.Enum):
        return obj.value
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


def _require_nonempty(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")


def _require_positive(value: object, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive int, got {value!r}")


def _check_keys(data: dict[str, Any], allowed: set[str], required: set[str], what: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{what}: unknown field(s) {sorted(unknown)}")
    missing = required - set(data)
    if missing:
        raise ValueError(f"{what}: missing required field(s) {sorted(missing)}")


def _from_list(value: object, item_cls: type[_Item], field_name: str) -> list[_Item]:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list, got {value!r}")
    out: list[_Item] = []
    for item in value:
        if isinstance(item, dict):
            out.append(item_cls.from_dict(item))
        else:
            raise ValueError(f"{field_name} item must be an object, got {item!r}")
    return out


def _parse_lifetime(value: object) -> LifetimeMode:
    try:
        return LifetimeMode(value)
    except ValueError:
        raise ValueError(
            f"lifetime must be one of {[m.value for m in LifetimeMode]}, got {value!r}") from None


def _validate_lifetime(lifetime: LifetimeMode, lifetime_bound_s: int | None) -> None:
    if not isinstance(lifetime, LifetimeMode):
        raise ValueError(f"lifetime must be a LifetimeMode, got {lifetime!r}")
    if lifetime is LifetimeMode.TERMINATE_TIME_BOUND:
        if lifetime_bound_s is None:
            raise ValueError("TERMINATE_TIME_BOUND requires lifetime_bound_s (seconds)")
        _require_positive(lifetime_bound_s, "lifetime_bound_s")
    elif lifetime_bound_s is not None:
        raise ValueError(
            f"lifetime_bound_s is only allowed with TERMINATE_TIME_BOUND, not {lifetime.value}")


# --------------------------------------------------------------- spec ABC --

class JobSpec(ABC):
    """A job definition. Concrete specs live in ``cpu.py`` and ``ml.py``."""

    @property
    @abstractmethod
    def kind(self) -> JobKind:
        """Which kind of job this defines."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """The fields as JSON types."""

    @abstractmethod
    def to_json(self) -> str:
        """What the store keeps."""

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Raises ``ValueError`` for unknown or missing fields and bad values."""

    @classmethod
    @abstractmethod
    def from_json(cls, text: str) -> Self:
        """Like :meth:`from_dict`, from text."""


def spec_from_dict(kind: JobKind, data: dict[str, Any]) -> JobSpec:
    """The spec class for ``kind``, filled from ``data``. Raises ``ValueError`` like ``from_dict``."""
    # Local imports: cpu.py / ml.py import helpers from this module.
    if kind is JobKind.CPU:
        from .cpu import CPUJobSpec
        return CPUJobSpec.from_dict(data)
    if kind is JobKind.ML:
        from .ml import MLJobSpec
        return MLJobSpec.from_dict(data)
    raise ValueError(f"unknown job kind {kind!r}")


# -------------------------------------------------------------- job record -

@dataclass(frozen=True)
class Job:
    """One job as stored. A snapshot: ask the store again for changes."""

    id: str
    kind: JobKind
    status: JobStatus
    owner_id: str
    spec: JobSpec
    created_at: datetime
    updated_at: datetime
    name: str | None = None
    parent_job_id: str | None = None  # immediate spawner (e.g. an ML job); None = top-level
    pod_key: str | None = None        # ML jobs only: the Pod this job runs on (orchestrator-assigned)
    progress_pct: float = 0.0
    instance_id: str | None = None    # once provisioned; CPU jobs are 1:1, ML jobs via their Pod
    provider: str | None = None
    shape: str | None = None
    error: str | None = None
    exit_code: int | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    archived: bool = False  # manually archived via cloudctl; hidden from dashboard sections

    def __post_init__(self) -> None:
        _require_nonempty(self.id, "id")
        _require_nonempty(self.owner_id, "owner_id")
        if not (0.0 <= self.progress_pct <= 100.0):
            raise ValueError(f"progress_pct must be 0-100, got {self.progress_pct!r}")
        if not isinstance(self.spec, JobSpec) or self.spec.kind is not self.kind:
            raise ValueError(
                f"job {self.id} of kind {self.kind.value} needs a spec of that kind, "
                f"got {type(self.spec).__name__}")
        if self.pod_key is not None and self.kind is not JobKind.ML:
            raise ValueError(f"job {self.id}: pod_key is only for ML jobs")

    @property
    def is_terminal(self) -> bool:
        """Is it over? Only requeueing or reopening moves it again."""
        return self.status in TERMINAL_STATUSES

    def to_dict(self) -> dict[str, Any]:
        """The fields as JSON types, spec included."""
        return _jsonable(self)

    def to_json(self) -> str:
        """As text."""
        return json.dumps(self.to_dict())

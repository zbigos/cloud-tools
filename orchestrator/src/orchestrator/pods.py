"""Serving pods: the higher-level unit ML jobs run on.

A pod serves one model to several ML jobs at once (``--parallel`` slots on
the serving preset). Lifetime is a property of the pod, not of any one
job: ``TERMINATE_WHEN_DONE`` destroys it when its last job finishes,
``TERMINATE_TIME_BOUND`` destroys it at ``lifetime_bound_s`` after
provisioning, ``NO_TERMINATE`` never auto-destroys it. CPU jobs have no
pod — they own their instance directly and carry lifetime in their spec.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .schema import (
    LifetimeMode,
    _check_keys,
    _jsonable,
    _parse_lifetime,
    _require_nonempty,
    _require_positive,
    _validate_lifetime,
)


class PodStatus(str, enum.Enum):
    """Where a serving pod is in its life. :data:`POD_TRANSITIONS` says what may follow."""

    PROVISIONING = "provisioning"
    RUNNING = "running"
    TERMINATING = "terminating"
    TERMINATED = "terminated"


POD_TRANSITIONS: dict[PodStatus, frozenset[PodStatus]] = {
    PodStatus.PROVISIONING: frozenset({PodStatus.RUNNING, PodStatus.TERMINATED}),
    PodStatus.RUNNING: frozenset({PodStatus.TERMINATING, PodStatus.TERMINATED}),
    PodStatus.TERMINATING: frozenset({PodStatus.TERMINATED}),
    PodStatus.TERMINATED: frozenset(),
}


@dataclass(frozen=True)
class PodSpec:
    """What a pod serves. ``pod_key`` is *not* part of the spec: the
    orchestrator names it (``"<model>:<n>"``) based on how many jobs for
    that model are already running."""
    model: str                       # serving preset / model name
    shape: str                       # provider shape id, e.g. "gpu:NVIDIA A100 80GB PCIe"
    lifetime: LifetimeMode = LifetimeMode.TERMINATE_WHEN_DONE
    lifetime_bound_s: int | None = None
    max_jobs: int = 4                # how many ML jobs the pod serves at once

    def __post_init__(self) -> None:
        _require_nonempty(self.model, "model")
        _require_nonempty(self.shape, "shape")
        _require_positive(self.max_jobs, "max_jobs")
        _validate_lifetime(self.lifetime, self.lifetime_bound_s)

    def to_dict(self) -> dict[str, Any]:
        """All fields as JSON types, defaults included."""
        return _jsonable(self)

    def to_json(self) -> str:
        """As text. :meth:`from_json` reads it back."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PodSpec":
        """Raises ``ValueError`` for unknown or missing fields and bad values."""
        _check_keys(data, {"model", "shape", "lifetime", "lifetime_bound_s", "max_jobs"},
                    {"model", "shape"}, "PodSpec")
        return cls(
            model=data["model"], shape=data["shape"],
            lifetime=_parse_lifetime(data["lifetime"]) if "lifetime" in data
                     else LifetimeMode.TERMINATE_WHEN_DONE,
            lifetime_bound_s=data.get("lifetime_bound_s"),
            max_jobs=data.get("max_jobs", 4),
        )

    @classmethod
    def from_json(cls, text: str) -> "PodSpec":
        """Like :meth:`from_dict`, from text."""
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class Pod:
    """A stored pod. ``pod_key`` is its identity (e.g. ``"glimmer-1.5-1.8Mctx:1"``)."""
    pod_key: str
    model: str
    shape: str
    lifetime: LifetimeMode
    owner_id: str
    status: PodStatus
    created_at: datetime
    updated_at: datetime
    lifetime_bound_s: int | None = None
    max_jobs: int = 4
    instance_id: str | None = None
    provider: str | None = None
    terminated_at: datetime | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.pod_key, "pod_key")
        _require_nonempty(self.owner_id, "owner_id")
        _validate_lifetime(self.lifetime, self.lifetime_bound_s)

    @property
    def is_terminal(self) -> bool:
        """Is the pod gone for good?"""
        return self.status is PodStatus.TERMINATED

    def to_dict(self) -> dict[str, Any]:
        """The fields as JSON types."""
        return _jsonable(self)

    def to_json(self) -> str:
        """As text."""
        return json.dumps(self.to_dict())

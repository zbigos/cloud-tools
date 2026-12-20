"""Job definitions: the schema only, no execution, no I/O.

A :class:`Job` is a stored record. Its ``spec`` is the immutable definition
that was submitted: a :class:`CPUJobSpec` for a one-instance CPU job, or an
:class:`MLJobSpec` for an ML-agent job. Specs and jobs round-trip through
JSON (see ``to_dict`` / ``from_dict``); the store persists specs as JSON.

Lifecycle (enforced by :data:`ALLOWED_TRANSITIONS`, checked in the store)::

    queued -> provisioning -> setup -> running -> collecting -> destroying
                                                             -> succeeded
    provisioning / setup / running -> failed | cancelled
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
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

# ---------------------------------------------------------------- enums ----

class JobKind(str, enum.Enum):
    CPU = "cpu"
    ML = "ml"


class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    PROVISIONING = "provisioning"
    SETUP = "setup"            # CPU: configure + verify before the runtime command
    RUNNING = "running"        # CPU: runtime command; ML: agent working
    COLLECTING = "collecting"  # CPU: downloading downloads / logs
    DESTROYING = "destroying"  # CPU: destroying the (1 job = 1 instance) pod
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATUSES = frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED})

ALLOWED_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.PROVISIONING, JobStatus.CANCELLED}),
    JobStatus.PROVISIONING: frozenset({JobStatus.SETUP, JobStatus.RUNNING, JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.SETUP: frozenset({JobStatus.RUNNING, JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.RUNNING: frozenset({JobStatus.COLLECTING, JobStatus.DESTROYING, JobStatus.SUCCEEDED,
                                   JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.COLLECTING: frozenset({JobStatus.DESTROYING, JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.DESTROYING: frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED}),
    JobStatus.SUCCEEDED: frozenset(),
    JobStatus.FAILED: frozenset(),
    JobStatus.CANCELLED: frozenset(),
}


class ArtifactKind(str, enum.Enum):
    INPUT = "input"
    OUTPUT = "output"
    LOG = "log"


# ------------------------------------------------------------- helpers -----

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


def _require_nonempty(value: Any, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")


def _require_positive(value: Any, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive int, got {value!r}")


def _check_keys(data: dict, allowed: set[str], required: set[str], what: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{what}: unknown field(s) {sorted(unknown)}")
    missing = required - set(data)
    if missing:
        raise ValueError(f"{what}: missing required field(s) {sorted(missing)}")


def _from_list(value: Any, item_cls: type, field_name: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list, got {value!r}")
    out = []
    for item in value:
        if isinstance(item, dict):
            out.append(item_cls.from_dict(item))
        elif isinstance(item, str) and issubclass(item_cls, str):
            out.append(item)  # type: ignore[arg-type]
        else:
            raise ValueError(f"{field_name} item must be an object, got {item!r}")
    return out


# ----------------------------------------------------------- CPU jobs ------

@dataclass(frozen=True)
class DownloadSpec:
    """One thing to fetch from the instance after the job finishes."""
    remote: str          # path on the instance, relative to the work dir or absolute
    local: str           # host path to download into

    def __post_init__(self) -> None:
        _require_nonempty(self.remote, "DownloadSpec.remote")
        _require_nonempty(self.local, "DownloadSpec.local")

    def to_dict(self) -> dict:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DownloadSpec":
        _check_keys(data, {"remote", "local"}, {"remote", "local"}, "DownloadSpec")
        return cls(remote=data["remote"], local=data["local"])


@dataclass(frozen=True)
class CPUJobSpec:
    """A job that runs one command on one fresh instance.

    ``setup_commands`` run (in order) before ``command``; if any exits
    non-zero the job fails and its logs are fetched back to the host.
    Runtime logs live at ``log_remote`` on the instance until collection.
    """
    shape: str                       # provider shape id, e.g. "cpu3c-8"
    image: str
    command: str                     # runtime command, run after setup
    setup_commands: tuple[str, ...] = ()
    upload: str | None = None        # local dir to copy to the work dir first
    downloads: tuple[DownloadSpec, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    disk_gb: int = 10
    max_runtime_s: int | None = None  # provider-side auto-stop (dead-man's switch)
    spot: bool = False
    region: str | None = None
    volumes: tuple[str, ...] = ()     # "volume-id[:path]" entries
    log_remote: str = "/workspace/job/job.log"
    setup_log_remote: str = "/workspace/job/setup.log"

    def __post_init__(self) -> None:
        _require_nonempty(self.shape, "shape")
        _require_nonempty(self.image, "image")
        _require_nonempty(self.command, "command")
        if not isinstance(self.disk_gb, int) or self.disk_gb <= 0:
            raise ValueError(f"disk_gb must be a positive int, got {self.disk_gb!r}")
        if self.max_runtime_s is not None:
            _require_positive(self.max_runtime_s, "max_runtime_s")
        for name in ("log_remote", "setup_log_remote"):
            _require_nonempty(getattr(self, name), name)
        if any(not isinstance(c, str) or not c.strip() for c in self.setup_commands):
            raise ValueError("setup_commands must be non-empty strings")

    def to_dict(self) -> dict:
        return _jsonable(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict) -> "CPUJobSpec":
        _check_keys(data,
                    {"shape", "image", "command", "setup_commands", "upload", "downloads", "env",
                     "disk_gb", "max_runtime_s", "spot", "region", "volumes",
                     "log_remote", "setup_log_remote"},
                    {"shape", "image", "command"}, "CPUJobSpec")
        return cls(
            shape=data["shape"], image=data["image"], command=data["command"],
            setup_commands=tuple(data.get("setup_commands", [])),
            upload=data.get("upload"),
            downloads=tuple(_from_list(data.get("downloads", []), DownloadSpec, "downloads")),
            env=dict(data.get("env", {})),
            disk_gb=data.get("disk_gb", 10),
            max_runtime_s=data.get("max_runtime_s"),
            spot=bool(data.get("spot", False)),
            region=data.get("region"),
            volumes=tuple(data.get("volumes", [])),
            log_remote=data.get("log_remote", "/workspace/job/job.log"),
            setup_log_remote=data.get("setup_log_remote", "/workspace/job/setup.log"),
        )

    @classmethod
    def from_json(cls, text: str) -> "CPUJobSpec":
        return cls.from_dict(json.loads(text))


# ------------------------------------------------------------ ML jobs ------

@dataclass(frozen=True)
class ChatMessage:
    role: str  # system | user | assistant | tool
    content: str
    name: str | None = None
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"ChatMessage.role must be system/user/assistant/tool, got {self.role!r}")
        if not isinstance(self.content, str):
            raise ValueError(f"ChatMessage.content must be a string, got {self.content!r}")

    def to_dict(self) -> dict:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ChatMessage":
        _check_keys(data, {"role", "content", "name", "tool_call_id"}, {"role", "content"}, "ChatMessage")
        return cls(role=data["role"], content=data["content"],
                   name=data.get("name"), tool_call_id=data.get("tool_call_id"))


@dataclass
class MLContext:
    """Everything needed to resume an ML job: conversation, summary, state.

    The definition in :class:`MLJobSpec` carries the *initial* context; the
    store keeps the *current* one in its own table and bumps ``version``
    on every update, so a resumed run fetches the latest, not the original.
    """
    job_id: str | None = None
    messages: list[ChatMessage] = field(default_factory=list)
    summary: str | None = None
    state: dict[str, Any] = field(default_factory=dict)
    version: int = 0

    def __post_init__(self) -> None:
        if self.version < 0:
            raise ValueError(f"version must be >= 0, got {self.version!r}")

    @classmethod
    def empty(cls, job_id: str | None = None) -> "MLContext":
        return cls(job_id=job_id)

    def to_dict(self) -> dict:
        return _jsonable(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict) -> "MLContext":
        _check_keys(data, {"job_id", "messages", "summary", "state", "version"},
                    set(), "MLContext")
        return cls(job_id=data.get("job_id"),
                   messages=_from_list(data.get("messages", []), ChatMessage, "messages"),
                   summary=data.get("summary"),
                   state=dict(data.get("state", {})),
                   version=data.get("version", 0))

    @classmethod
    def from_json(cls, text: str) -> "MLContext":
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class MLJobSpec:
    """An agent job: a prompt for an ML model, plus how it may work.

    The runner (later) serves ``model`` and drives an agent with
    ``prompt`` / ``system_prompt``; ``allowed_tools`` declares what it may
    use, e.g. ``("cpu_job",)`` to spawn CPU jobs as child jobs.
    ``inputs`` are artifact ids (see the store) the job should receive.
    """
    prompt: str
    model: str                       # serving preset / model name, e.g. "glimmer-1.5-1.8Mctx"
    system_prompt: str | None = None
    max_turns: int | None = None
    max_runtime_s: int | None = None
    max_cost_per_hr: float | None = None
    allowed_tools: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()     # artifact ids
    output_dir: str | None = None    # host dir for the job's outputs
    context: MLContext = field(default_factory=MLContext)

    def __post_init__(self) -> None:
        _require_nonempty(self.prompt, "prompt")
        _require_nonempty(self.model, "model")
        if self.max_turns is not None:
            _require_positive(self.max_turns, "max_turns")
        if self.max_runtime_s is not None:
            _require_positive(self.max_runtime_s, "max_runtime_s")
        if self.max_cost_per_hr is not None and self.max_cost_per_hr <= 0:
            raise ValueError(f"max_cost_per_hr must be positive, got {self.max_cost_per_hr!r}")

    def to_dict(self) -> dict:
        return _jsonable(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict) -> "MLJobSpec":
        _check_keys(data,
                    {"prompt", "model", "system_prompt", "max_turns", "max_runtime_s",
                     "max_cost_per_hr", "allowed_tools", "inputs", "output_dir", "context"},
                    {"prompt", "model"}, "MLJobSpec")
        return cls(
            prompt=data["prompt"], model=data["model"],
            system_prompt=data.get("system_prompt"),
            max_turns=data.get("max_turns"),
            max_runtime_s=data.get("max_runtime_s"),
            max_cost_per_hr=data.get("max_cost_per_hr"),
            allowed_tools=tuple(data.get("allowed_tools", [])),
            inputs=tuple(data.get("inputs", [])),
            output_dir=data.get("output_dir"),
            context=MLContext.from_dict(data["context"]) if "context" in data else MLContext(),
        )

    @classmethod
    def from_json(cls, text: str) -> "MLJobSpec":
        return cls.from_dict(json.loads(text))


JobSpec = CPUJobSpec | MLJobSpec


def spec_from_dict(kind: JobKind, data: dict) -> JobSpec:
    if kind is JobKind.CPU:
        return CPUJobSpec.from_dict(data)
    if kind is JobKind.ML:
        return MLJobSpec.from_dict(data)
    raise ValueError(f"unknown job kind {kind!r}")


# -------------------------------------------------------------- job record -

@dataclass(frozen=True)
class Job:
    id: str
    kind: JobKind
    status: JobStatus
    owner_id: str
    spec: JobSpec
    created_at: datetime
    updated_at: datetime
    name: str | None = None
    parent_job_id: str | None = None  # immediate spawner (e.g. an ML job); None = top-level
    progress_pct: float = 0.0
    instance_id: str | None = None    # 1 job = 1 instance, once provisioned
    provider: str | None = None
    shape: str | None = None
    error: str | None = None
    exit_code: int | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.id, "id")
        _require_nonempty(self.owner_id, "owner_id")
        if not (0.0 <= self.progress_pct <= 100.0):
            raise ValueError(f"progress_pct must be 0-100, got {self.progress_pct!r}")
        if self.kind is JobKind.CPU and not isinstance(self.spec, CPUJobSpec):
            raise ValueError(f"CPU job {self.id} needs a CPUJobSpec, got {type(self.spec).__name__}")
        if self.kind is JobKind.ML and not isinstance(self.spec, MLJobSpec):
            raise ValueError(f"ML job {self.id} needs an MLJobSpec, got {type(self.spec).__name__}")

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def to_dict(self) -> dict:
        return _jsonable(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

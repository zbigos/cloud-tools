"""CPU jobs: the definition of one command on one fresh pod."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .schema import (
    JobKind,
    JobSpec,
    LifetimeMode,
    _check_keys,
    _from_list,
    _jsonable,
    _parse_lifetime,
    _require_nonempty,
    _validate_lifetime,
)


@dataclass(frozen=True)
class DownloadSpec:
    """One thing to fetch from the instance after the job finishes."""
    remote: str          # path on the instance, relative to the work dir or absolute
    local: str           # host path to download into

    def __post_init__(self) -> None:
        _require_nonempty(self.remote, "DownloadSpec.remote")
        _require_nonempty(self.local, "DownloadSpec.local")

    def to_dict(self) -> dict[str, Any]:
        """The fields as JSON types."""
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DownloadSpec":
        """Raises ``ValueError`` for unknown or missing fields."""
        _check_keys(data, {"remote", "local"}, {"remote", "local"}, "DownloadSpec")
        return cls(remote=data["remote"], local=data["local"])


@dataclass(frozen=True)
class CPUJobSpec(JobSpec):
    """A job that runs one command on one fresh instance.

    ``setup_commands`` run (in order) before ``command``; if any exits
    non-zero the job fails and its logs are fetched back to the host.
    Runtime logs live at ``log_remote`` on the instance until collection.

    Lifetime (see :class:`LifetimeMode`): ``TERMINATE_WHEN_DONE`` (default)
    destroys the pod after collection; ``TERMINATE_TIME_BOUND`` destroys it
    at ``lifetime_bound_s`` after provisioning, whatever the job has done;
    ``NO_TERMINATE`` never auto-destroys it.
    """
    shape: str                       # provider shape id, e.g. "cpu3c-8"
    image: str
    command: str                     # runtime command, run after setup
    setup_commands: tuple[str, ...] = ()
    upload: str | None = None        # local dir to copy to the work dir first
    downloads: tuple[DownloadSpec, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    disk_gb: int = 10
    lifetime: LifetimeMode = LifetimeMode.TERMINATE_WHEN_DONE
    lifetime_bound_s: int | None = None
    spot: bool = False
    region: str | None = None
    volumes: tuple[str, ...] = ()     # "volume-id[:path]" entries
    log_remote: str = "/workspace/job/job.log"
    setup_log_remote: str = "/workspace/job/setup.log"

    @property
    def kind(self) -> JobKind:
        """Always ``JobKind.CPU``."""
        return JobKind.CPU

    def __post_init__(self) -> None:
        _require_nonempty(self.shape, "shape")
        _require_nonempty(self.image, "image")
        _require_nonempty(self.command, "command")
        if not isinstance(self.disk_gb, int) or self.disk_gb <= 0:
            raise ValueError(f"disk_gb must be a positive int, got {self.disk_gb!r}")
        _validate_lifetime(self.lifetime, self.lifetime_bound_s)
        for name in ("log_remote", "setup_log_remote"):
            _require_nonempty(getattr(self, name), name)
        if any(not isinstance(c, str) or not c.strip() for c in self.setup_commands):
            raise ValueError("setup_commands must be non-empty strings")

    def to_dict(self) -> dict[str, Any]:
        """All fields as JSON types, defaults included."""
        return _jsonable(self)

    def to_json(self) -> str:
        """What the store keeps. :meth:`from_json` reads it back."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CPUJobSpec":
        """Raises ``ValueError`` for unknown or missing fields and bad values. Agents write these too."""
        _check_keys(data,
                    {"shape", "image", "command", "setup_commands", "upload", "downloads", "env",
                     "disk_gb", "lifetime", "lifetime_bound_s", "spot", "region", "volumes",
                     "log_remote", "setup_log_remote"},
                    {"shape", "image", "command"}, "CPUJobSpec")
        return cls(
            shape=data["shape"], image=data["image"], command=data["command"],
            setup_commands=tuple(data.get("setup_commands", [])),
            upload=data.get("upload"),
            downloads=tuple(_from_list(data.get("downloads", []), DownloadSpec, "downloads")),
            env=dict(data.get("env", {})),
            disk_gb=data.get("disk_gb", 10),
            lifetime=_parse_lifetime(data["lifetime"]) if "lifetime" in data
                     else LifetimeMode.TERMINATE_WHEN_DONE,
            lifetime_bound_s=data.get("lifetime_bound_s"),
            spot=bool(data.get("spot", False)),
            region=data.get("region"),
            volumes=tuple(data.get("volumes", [])),
            log_remote=data.get("log_remote", "/workspace/job/job.log"),
            setup_log_remote=data.get("setup_log_remote", "/workspace/job/setup.log"),
        )

    @classmethod
    def from_json(cls, text: str) -> "CPUJobSpec":
        """Like :meth:`from_dict`, from text."""
        return cls.from_dict(json.loads(text))

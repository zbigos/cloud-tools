"""Config file: ``$PODCTL_CONFIG`` or ``~/.config/podctl/config.toml``.

It says *where* credentials live, never holds them. Example::

    default_provider = "runpod"
    credential_sources = ["env", "keyring", "command"]   # lookup order

    [providers.runpod]
    ssh_public_key = "~/.ssh/id_ed25519.pub"
    ssh_private_key = "~/.ssh/id_ed25519"
    max_cost_per_hr = 2.0          # refuse to create anything pricier

    [providers.runpod.credentials]
    read_command  = "op read op://Private/RunPod/read-key"
    write_command = "op read op://Private/RunPod/write-key"
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .credentials import (
    CommandSource,
    CredentialError,
    CredentialResolver,
    CredentialSource,
    EnvSource,
    KeyringSource,
    Scope,
)

class ConfigError(ValueError):
    """The config file that was asked for doesn't exist."""


_SECRETISH = re.compile(r"(api_?key|token|secret|password)$", re.I)


def default_path() -> Path:
    """``$PODCTL_CONFIG``, else ``podctl/config.toml`` under ``$XDG_CONFIG_HOME`` or ``~/.config``."""
    if p := os.environ.get("PODCTL_CONFIG"):
        return Path(p).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(base).expanduser() / "podctl" / "config.toml"


@dataclass
class Config:
    """The parsed config file. Without a file, the defaults below apply."""

    default_provider: str = "runpod"
    credential_sources: list[str] = field(default_factory=lambda: ["env", "keyring", "command"])
    providers: dict[str, dict[str, Any]] = field(default_factory=dict)
    path: Path | None = None

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        """Read ``path`` or the default path.

        No file at the default place is fine. One named by ``path`` or ``$PODCTL_CONFIG`` must
        exist: going on without it would drop limits such as ``max_cost_per_hr``. Raises
        ConfigError if it doesn't, CredentialError if the file contains a key, and
        tomllib.TOMLDecodeError if it is not TOML.
        """
        named = path is not None or bool(os.environ.get("PODCTL_CONFIG"))
        path = path or default_path()
        if not path.exists():
            if named:
                raise ConfigError(f"no config file at {path}")
            return cls(path=path)
        data = tomllib.loads(path.read_text())
        _reject_inline_secrets(data, path)
        return cls(
            default_provider=data.get("default_provider", "runpod"),
            credential_sources=list(data.get("credential_sources", ["env", "keyring", "command"])),
            providers=dict(data.get("providers", {})),
            path=path,
        )

    def provider_settings(self, provider: str) -> dict[str, Any]:
        """A copy of ``[providers.<provider>]``; empty if there is no such section."""
        return dict(self.providers.get(provider, {}))

    def resolver(self) -> CredentialResolver:
        """The credential sources in configured order. Raises CredentialError for an unknown source name."""
        commands: dict[tuple[str, Scope], str] = {}
        for prov, settings in self.providers.items():
            creds = settings.get("credentials", {})
            for scope in Scope:
                if cmd := creds.get(f"{scope.value}_command"):
                    commands[(prov, scope)] = cmd
        available: dict[str, CredentialSource] = {
            "env": EnvSource(),
            "keyring": KeyringSource(),
            "command": CommandSource(commands),
        }
        sources = []
        for name in self.credential_sources:
            if name not in available:
                raise CredentialError(f"unknown credential source {name!r} in {self.path}")
            sources.append(available[name])
        return CredentialResolver(sources)


def _reject_inline_secrets(node: object, path: Path, trail: str = "") -> None:
    """Fail loudly if someone pastes a key into the config file."""
    if isinstance(node, dict):
        for k, v in node.items():
            here = f"{trail}.{k}" if trail else k
            if isinstance(v, str) and _SECRETISH.search(k) and not k.endswith("_command"):
                raise CredentialError(
                    f"{path}: '{here}' looks like an inline secret. podctl does not read keys "
                    f"from its config file; use env vars, `podctl creds set`, or a *_command."
                )
            _reject_inline_secrets(v, path, here)

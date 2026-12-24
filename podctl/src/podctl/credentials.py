"""Credential handling.

Design rules:

* Keys are **scoped**: ``read`` and ``write``. Read-only calls (list, balance,
  shapes) use the read key. Mutations (create/destroy) require a write key and
  will never fall back to a read key. A read call may fall back to the write
  key if no read key exists, but logs that it did.
* Keys are resolved **lazily**: the write key is not even looked up until you
  do something that mutates. ``podctl ls`` never touches your write key.
* Keys never live in podctl's config file. They come from a chain of sources:
  environment variables, the OS keyring, or an external command (``op``,
  ``pass``, ``bw``, ``vault`` ...). The config file only says *where* to look.
* :class:`Secret` redacts itself in ``repr``/``str``/logs/tracebacks; you must
  call ``.reveal()`` to get the value, which only the HTTP layer does.
"""

from __future__ import annotations

import enum
import logging
import os
import shlex
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import NoReturn

log = logging.getLogger(__name__)

KEYRING_SERVICE = "podctl"


class Scope(str, enum.Enum):
    """What a key may do. Every provider call asks for exactly one."""

    READ = "read"
    WRITE = "write"


class CredentialError(RuntimeError):
    """No usable key, or a source that failed."""


class Secret:
    """A string that refuses to print itself."""

    __slots__ = ("_value", "source")

    def __init__(self, value: str, source: str) -> None:
        if not value or not value.strip():
            raise CredentialError(f"empty credential from {source}")
        self._value = value.strip()
        self.source = source

    def reveal(self) -> str:
        """The actual key. Only for the HTTP layer and for passing a token on to a pod."""
        return self._value

    def __repr__(self) -> str:
        return f"Secret(source={self.source!r}, value='***')"

    __str__ = __repr__

    def __reduce__(self) -> NoReturn:  # no pickling secrets to disk by accident
        raise TypeError("Secret is not picklable")


class CredentialSource(ABC):
    """One place to look for keys. Subclass it for another one."""

    name: str

    @abstractmethod
    def get(self, provider: str, scope: Scope) -> Secret | None:
        """The key, or None to let the next source try. Raising ends the search."""

    def describe(self, provider: str, scope: Scope) -> str:
        """Where this source would look, for the "no credential" message."""
        return self.name


class EnvSource(CredentialSource):
    """``<PROVIDER>_<SCOPE>_KEY``; write also accepts ``<PROVIDER>_API_KEY``.

    e.g. RUNPOD_READ_KEY, RUNPOD_WRITE_KEY (or RUNPOD_API_KEY).
    """

    name = "env"

    def __init__(self, environ: Mapping[str, str] | None = None) -> None:
        self._env = os.environ if environ is None else environ

    def var_names(self, provider: str, scope: Scope) -> list[str]:
        """The variables to look at, most specific first."""
        p = provider.upper().replace("-", "_")
        names = [f"{p}_{scope.value.upper()}_KEY"]
        if scope is Scope.WRITE:
            names.append(f"{p}_API_KEY")
        return names

    def get(self, provider: str, scope: Scope) -> Secret | None:
        """The first variable that is set and not empty."""
        for var in self.var_names(provider, scope):
            val = self._env.get(var)
            if val:
                return Secret(val, f"env:{var}")
        return None

    def describe(self, provider: str, scope: Scope) -> str:
        """The variable names, separated by ``|``."""
        return "env:" + "|".join(self.var_names(provider, scope))


class KeyringSource(CredentialSource):
    """OS keychain (macOS Keychain, Secret Service, Windows Credential Locker).

    Entry: service ``podctl``, username ``<provider>:<scope>``.
    Requires ``pip install podctl[keyring]``; silently skipped otherwise.
    """

    name = "keyring"

    @staticmethod
    def _kr() -> ModuleType | None:
        try:
            import keyring
        except ImportError:
            return None
        return keyring

    @staticmethod
    def username(provider: str, scope: Scope) -> str:
        """The keyring entry's user name for this key."""
        return f"{provider}:{scope.value}"

    def get(self, provider: str, scope: Scope) -> Secret | None:
        """None if there is no entry, no keyring package, or the keyring cannot be opened."""
        kr = self._kr()
        if kr is None:
            return None
        try:
            val: str | None = kr.get_password(KEYRING_SERVICE, self.username(provider, scope))
        except Exception as e:  # locked keychain, no backend, ...
            log.debug("keyring lookup failed: %s", e)
            return None
        return Secret(val, f"keyring:{self.username(provider, scope)}") if val else None

    def set(self, provider: str, scope: Scope, value: str) -> None:
        """Store or replace a key. Raises CredentialError if the keyring package is missing."""
        kr = self._kr()
        if kr is None:
            raise CredentialError("keyring not installed: pip install 'podctl[keyring]'")
        kr.set_password(KEYRING_SERVICE, self.username(provider, scope), value.strip())

    def delete(self, provider: str, scope: Scope) -> None:
        """Remove a key. Raises CredentialError if the keyring package is missing, and the
        keyring's own error if there is no such entry."""
        kr = self._kr()
        if kr is None:
            raise CredentialError("keyring not installed: pip install 'podctl[keyring]'")
        kr.delete_password(KEYRING_SERVICE, self.username(provider, scope))

    def describe(self, provider: str, scope: Scope) -> str:
        """The entry it looks for, and whether the keyring package is installed."""
        avail = "" if self._kr() else " (not installed)"
        return f"keyring:{KEYRING_SERVICE}/{self.username(provider, scope)}{avail}"


class CommandSource(CredentialSource):
    """Run an external command and use its stdout, like AWS ``credential_process``.

    Configured per provider/scope, e.g. in config.toml::

        [providers.runpod.credentials]
        read_command  = "op read op://Private/RunPod/read-key"
        write_command = "pass show runpod/write"
    """

    name = "command"

    def __init__(self, commands: Mapping[tuple[str, Scope], str] | None = None, timeout: float = 30) -> None:
        self._commands = dict(commands or {})
        self._timeout = timeout

    def get(self, provider: str, scope: Scope) -> Secret | None:
        """Runs the command, which may prompt you. None if none is configured;
        CredentialError if it is not found, fails or times out."""
        cmd = self._commands.get((provider, scope))
        if not cmd:
            return None
        try:
            out = subprocess.run(
                shlex.split(cmd), capture_output=True, text=True, timeout=self._timeout, check=True
            )
        except FileNotFoundError as e:
            raise CredentialError(f"credential command not found: {cmd!r}") from e
        except subprocess.CalledProcessError as e:
            # stderr only; stdout may contain a partial secret
            raise CredentialError(
                f"credential command failed ({e.returncode}): {cmd!r}: {e.stderr.strip()[:200]}"
            ) from None
        except subprocess.TimeoutExpired:
            raise CredentialError(f"credential command timed out: {cmd!r}") from None
        return Secret(out.stdout, f"command:{shlex.split(cmd)[0]}")

    def describe(self, provider: str, scope: Scope) -> str:
        """The configured command line."""
        cmd = self._commands.get((provider, scope))
        return f"command:{cmd}" if cmd else "command:(not configured)"


@dataclass
class Resolution:
    """One line of ``podctl creds status``: the key found for a scope, or why there is none."""

    scope: Scope
    secret: Secret | None
    note: str = ""


class CredentialResolver:
    """Walks sources in order; caches per process; enforces scope rules."""

    def __init__(self, sources: Iterable[CredentialSource]) -> None:
        self.sources = list(sources)
        self._cache: dict[tuple[str, Scope], Secret | None] = {}

    def _lookup(self, provider: str, scope: Scope) -> Secret | None:
        key = (provider, scope)
        if key not in self._cache:
            found = None
            for src in self.sources:
                found = src.get(provider, scope)
                if found:
                    break
            self._cache[key] = found
        return self._cache[key]

    def get(self, provider: str, scope: Scope) -> Secret:
        """The key for a call. Raises CredentialError, listing the places tried, if there is none."""
        if scope is Scope.WRITE:
            s = self._lookup(provider, Scope.WRITE)
            if s is None:
                raise CredentialError(self._missing_msg(provider, Scope.WRITE))
            return s
        s = self._lookup(provider, Scope.READ)
        if s is not None:
            return s
        s = self._lookup(provider, Scope.WRITE)
        if s is not None:
            log.info("no %s read key; using write key (%s) for a read call", provider, s.source)
            return s
        raise CredentialError(self._missing_msg(provider, Scope.READ))

    def status(self, provider: str) -> list[Resolution]:
        """Look up both scopes, the write key too, without falling back. Failures end up in ``note``."""
        out = []
        for scope in Scope:
            try:
                s = self._lookup(provider, scope)
                out.append(Resolution(scope, s))
            except CredentialError as e:
                out.append(Resolution(scope, None, str(e)))
        return out

    def _missing_msg(self, provider: str, scope: Scope) -> str:
        tried = ", ".join(src.describe(provider, scope) for src in self.sources)
        hint = ""
        if scope is Scope.WRITE:
            hint = f"\n  hint: podctl creds set {provider} --scope write   (stores in OS keyring)"
        return f"no {scope.value} credential for {provider!r}; tried: {tried}{hint}"

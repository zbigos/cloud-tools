"""Is the scheduler alive, and which daemon is it? Kept in the database.

The daemon writes, the UI and ``cloudctl`` read. "Running" is a setting the operator
chose; only a recent heartbeat shows that something acts on it.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import TypedDict

from .settings import SettingsStore

TICK_KEY = "last_tick_at"
ERROR_KEY = "last_error"
DAEMON_KEY = "daemon"
STALE_AFTER_S = 60.0  # podctl calls within a tick can take a while; see also stale_after()


class LastError(TypedDict):
    """The last thing that failed in a tick: when, in which stage, and how."""

    at: str
    where: str
    error: str


class DaemonInfo(TypedDict):
    """Written once by every daemon that starts."""

    pid: int
    started_at: str
    url: str
    reattached: int  # CPU runs that were still going and are followed again


class HeartbeatState(TypedDict):
    """``stale`` means that no tick has finished for a while, so nothing acts on the settings."""

    last_tick_at: str | None
    stale: bool
    last_error: LastError | None


class Heartbeat:
    """Written by the scheduler after every tick."""

    def __init__(self, store: SettingsStore, tick_seconds: float) -> None:
        self._store = store
        self._stale_after = max(STALE_AFTER_S, 5 * tick_seconds)

    def beat(self) -> None:
        """Record that a tick finished just now."""
        self._store.set_setting(TICK_KEY, datetime.now(timezone.utc).isoformat())

    def failed(self, where: str, error: Exception) -> None:
        """Remember an error for the dashboard. Only the last one is kept."""
        entry: LastError = {"at": datetime.now(timezone.utc).isoformat(), "where": where,
                            "error": f"{type(error).__name__}: {error}"[:1000]}
        self._store.set_setting(ERROR_KEY, json.dumps(entry))

    def state(self) -> HeartbeatState:
        """For the dashboard and ``/api/state``."""
        last, error = self._store.get_setting(TICK_KEY), self._store.get_setting(ERROR_KEY)
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(last)).total_seconds() if last else None
        return {"last_tick_at": last, "stale": age is None or age > self._stale_after,
                "last_error": json.loads(error) if error else None}


def announce(store: SettingsStore, info: DaemonInfo) -> None:
    """Record which daemon works on this database."""
    store.set_setting(DAEMON_KEY, json.dumps(info))


def current_daemon(store: SettingsStore) -> DaemonInfo | None:
    """The daemon that last started. It may be gone; :meth:`InstanceLock.holder` knows."""
    text = store.get_setting(DAEMON_KEY)
    return json.loads(text) if text else None

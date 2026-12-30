"""The database file: where it is, how it is opened, and how times are written.

Every method of the table classes opens its own connection (WAL mode, foreign keys on), so
threads and processes share nothing but the file.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

from .db_schema import init_db


def default_db_path() -> Path:
    """``$ORCHESTRATOR_DB``, else ``orchestrator/jobs.db`` under ``$XDG_DATA_HOME`` or ``~/.local/share``."""
    if p := os.environ.get("ORCHESTRATOR_DB"):
        return Path(p).expanduser()
    base = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(base).expanduser() / "orchestrator" / "jobs.db"


def utc_now() -> datetime:
    """All stored times are UTC, with their offset."""
    return datetime.now(timezone.utc)


def iso(dt: datetime | None) -> str | None:
    """A time as the database keeps it."""
    return dt.isoformat() if dt else None


def parse_time(ts: str) -> datetime:
    """Reads what :func:`iso` wrote."""
    return datetime.fromisoformat(ts)


def parse_time_or_none(ts: str | None) -> datetime | None:
    """For columns that may be empty."""
    return parse_time(ts) if ts else None


class Database:
    """One SQLite file. The table classes build on this and hold no state of their own."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path).expanduser() if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            init_db(conn)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            # WAL + NORMAL survives a killed process; only a power cut can lose the last commits.
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA busy_timeout = 30000")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def commit_counter(self) -> Iterator[Callable[[], int]]:
        """A function whose result changes whenever anyone commits, other processes included.

        Reads no table, so it can be called often. Use it in the thread that opened it.
        """
        with self._connect() as conn:
            yield lambda: int(conn.execute("PRAGMA data_version").fetchone()[0])

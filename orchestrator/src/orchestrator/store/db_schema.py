"""SQLite schema: an ordered list of migrations, and nothing about jobs.

To change the schema, append ``(version, function)`` to :data:`MIGRATIONS` and never edit
an older entry. Each one runs in its own transaction, so a crash leaves the database at
the version before or after it. The version is kept in the ``meta`` table.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable


class DatabaseTooNewError(RuntimeError):
    """The database was written by a newer version of this code."""


def _run(conn: sqlite3.Connection, ddl: str) -> None:
    """Like ``executescript``, which can't be used here: it commits first."""
    for statement in ddl.split(";"):
        if statement.strip():
            conn.execute(statement)


def _add_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    if column not in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _v1_jobs(conn: sqlite3.Connection) -> None:
    _run(conn, """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,
    status        TEXT NOT NULL,
    owner_id      TEXT NOT NULL,
    parent_job_id TEXT REFERENCES jobs(id),
    name          TEXT,
    spec_json     TEXT NOT NULL,
    progress_pct  REAL NOT NULL DEFAULT 0.0,
    instance_id   TEXT,
    provider      TEXT,
    shape         TEXT,
    error         TEXT,
    exit_code     INTEGER,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    started_at    TEXT,
    finished_at   TEXT
);
CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner_id);
CREATE INDEX IF NOT EXISTS jobs_parent ON jobs(parent_job_id);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS jobs_kind ON jobs(kind);
CREATE TABLE IF NOT EXISTS artifacts (
    id          TEXT PRIMARY KEY,
    job_id      TEXT NOT NULL REFERENCES jobs(id),
    kind        TEXT NOT NULL,
    name        TEXT NOT NULL,
    path        TEXT,
    remote_path TEXT,
    sha256      TEXT,
    size_bytes  INTEGER,
    media_type  TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS artifacts_job ON artifacts(job_id);
CREATE TABLE IF NOT EXISTS ml_contexts (
    job_id      TEXT PRIMARY KEY REFERENCES jobs(id),
    version     INTEGER NOT NULL,
    context_json TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
""")


def _v2_pods(conn: sqlite3.Connection) -> None:
    _run(conn, """
CREATE TABLE IF NOT EXISTS pods (
    pod_key         TEXT PRIMARY KEY,
    model           TEXT NOT NULL,
    shape           TEXT NOT NULL,
    lifetime        TEXT NOT NULL,
    lifetime_bound_s INTEGER,
    max_jobs        INTEGER NOT NULL DEFAULT 4,
    owner_id        TEXT NOT NULL,
    status          TEXT NOT NULL,
    instance_id     TEXT,
    provider        TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    terminated_at   TEXT
);
CREATE INDEX IF NOT EXISTS pods_model ON pods(model);
""")
    _add_column(conn, "jobs", "pod_key", "TEXT REFERENCES pods(pod_key)")


def _v3_notifications(conn: sqlite3.Connection) -> None:
    _run(conn, """
CREATE TABLE IF NOT EXISTS notifications (
    id            TEXT PRIMARY KEY,
    job_id        TEXT REFERENCES jobs(id),
    event         TEXT NOT NULL,
    message       TEXT NOT NULL,
    payload_json  TEXT NOT NULL DEFAULT '{}',
    status        TEXT NOT NULL DEFAULT 'pending',
    deliveries_json TEXT NOT NULL DEFAULT '[]',
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS notifications_job ON notifications(job_id);
CREATE INDEX IF NOT EXISTS notifications_created ON notifications(created_at);
""")


def _v4_archived(conn: sqlite3.Connection) -> None:
    _add_column(conn, "jobs", "archived", "INTEGER NOT NULL DEFAULT 0")


def _v5_cpu_runs(conn: sqlite3.Connection) -> None:
    """The ledger of what CPU jobs cost; see ``money/ledger.py`` for what the columns mean."""
    _run(conn, """
CREATE TABLE cpu_runs (
    job_id        TEXT PRIMARY KEY REFERENCES jobs(id),
    budget_job_id TEXT REFERENCES jobs(id),
    state         TEXT NOT NULL DEFAULT 'waiting',
    instance_id   TEXT,
    rate_per_hr   REAL,
    started_at    TEXT,
    ended_at      TEXT,
    stop_at       TEXT,
    stop_known    INTEGER NOT NULL DEFAULT 1,
    span_s        REAL,
    attempts      INTEGER NOT NULL DEFAULT 0,
    failures      INTEGER NOT NULL DEFAULT 0,
    not_before    TEXT,
    prior_usd     REAL NOT NULL DEFAULT 0,
    note          TEXT
);
CREATE INDEX cpu_runs_state ON cpu_runs(state);
CREATE INDEX cpu_runs_budget ON cpu_runs(budget_job_id);
""")


MIGRATIONS: list[tuple[int, Callable[[sqlite3.Connection], None]]] = [
    (1, _v1_jobs),
    (2, _v2_pods),
    (3, _v3_notifications),
    (4, _v4_archived),
    (5, _v5_cpu_runs),
]
SCHEMA_VERSION = str(MIGRATIONS[-1][0])


def _version(conn: sqlite3.Connection) -> int:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone() is None:
        return 0
    row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    return int(row[0]) if row else 0


def init_db(conn: sqlite3.Connection) -> None:
    """Bring the database to :data:`SCHEMA_VERSION`, one transaction per migration."""
    newest = MIGRATIONS[-1][0]
    if (found := _version(conn)) > newest:
        raise DatabaseTooNewError(
            f"this database has schema version {found}, but this code only knows up to {newest}. "
            "Update the orchestrator, or point it at another database with --db.")
    for version, migrate in MIGRATIONS:
        if version <= _version(conn):
            continue
        conn.execute("BEGIN IMMEDIATE")
        try:
            if version > _version(conn):  # nobody else got here first
                migrate(conn)
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)", (str(version),))
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

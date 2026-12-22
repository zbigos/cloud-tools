"""SQLite database schema (DDL only, no job logic).

Bump :data:`SCHEMA_VERSION` whenever the DDL changes and add the migration
to :func:`init_db`; the version is recorded in the ``meta`` table so a
stale file is detectable. Job/spec definitions live in ``schema.py``,
``cpu.py`` and ``ml.py``; this module only says how they are stored.
"""

from __future__ import annotations

import sqlite3

SCHEMA_VERSION = "4"

DDL = """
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
    pod_key       TEXT REFERENCES pods(pod_key),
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
    finished_at   TEXT,
    archived      INTEGER NOT NULL DEFAULT 0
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
CREATE TABLE IF NOT EXISTS notifications (
    id            TEXT PRIMARY KEY,
    job_id        TEXT REFERENCES jobs(id),
    event         TEXT NOT NULL,
    message       TEXT NOT NULL,
    payload_json  TEXT NOT NULL DEFAULT '{}',
    status        TEXT NOT NULL DEFAULT 'pending',  -- pending -> sent (all deliveries ok) | partial
    deliveries_json TEXT NOT NULL DEFAULT '[]',
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS notifications_job ON notifications(job_id);
CREATE INDEX IF NOT EXISTS notifications_created ON notifications(created_at);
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
CREATE TABLE IF NOT EXISTS ml_contexts (
    job_id      TEXT PRIMARY KEY REFERENCES jobs(id),
    version     INTEGER NOT NULL,
    context_json TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
"""


def init_db(conn: sqlite3.Connection) -> None:
    """Create all tables idempotently, migrate v1 -> v2 -> v3, stamp the version.

    v2 adds the ``pods`` table and ``jobs.pod_key``; v3 adds ``notifications``.
    Older databases get the new tables from the DDL and the ``pod_key``
    column via the migration below; specs stored in ``spec_json`` are
    unchanged (ML specs never carried lifetime).
    """
    conn.executescript(DDL)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
    if "pod_key" not in cols:
        conn.execute("ALTER TABLE jobs ADD COLUMN pod_key TEXT REFERENCES pods(pod_key)")
    if "archived" not in cols:
        conn.execute("ALTER TABLE jobs ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
                 (SCHEMA_VERSION,))
    conn.commit()

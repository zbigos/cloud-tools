-- A database made by the version 4 code (commit 9269a24), dumped with iterdump().
BEGIN TRANSACTION;
CREATE TABLE artifacts (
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
CREATE TABLE jobs (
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
INSERT INTO "jobs" VALUES('ml1','ml','succeeded','o',NULL,NULL,'agent','{"prompt": "p", "model": "m"}',0.0,NULL,NULL,NULL,NULL,NULL,'2026-12-20T10:00:00+00:00','2026-12-20T10:00:00+00:00',NULL,NULL,1);
INSERT INTO "jobs" VALUES('cpu1','cpu','queued','o','ml1',NULL,'band','{"shape": "s", "image": "i", "command": "c"}',0.0,NULL,NULL,NULL,NULL,NULL,'2026-12-20T10:00:00+00:00','2026-12-20T10:00:00+00:00',NULL,NULL,0);
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
INSERT INTO "meta" VALUES('schema_version','4');
CREATE TABLE ml_contexts (
    job_id      TEXT PRIMARY KEY REFERENCES jobs(id),
    version     INTEGER NOT NULL,
    context_json TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE notifications (
    id            TEXT PRIMARY KEY,
    job_id        TEXT REFERENCES jobs(id),
    event         TEXT NOT NULL,
    message       TEXT NOT NULL,
    payload_json  TEXT NOT NULL DEFAULT '{}',
    status        TEXT NOT NULL DEFAULT 'pending',  -- pending -> sent (all deliveries ok) | partial
    deliveries_json TEXT NOT NULL DEFAULT '[]',
    created_at    TEXT NOT NULL
);
CREATE TABLE pods (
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
CREATE INDEX jobs_owner ON jobs(owner_id);
CREATE INDEX jobs_parent ON jobs(parent_job_id);
CREATE INDEX jobs_status ON jobs(status);
CREATE INDEX jobs_kind ON jobs(kind);
CREATE INDEX artifacts_job ON artifacts(job_id);
CREATE INDEX notifications_job ON notifications(job_id);
CREATE INDEX notifications_created ON notifications(created_at);
CREATE INDEX pods_model ON pods(model);
COMMIT;

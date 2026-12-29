"""Opening databases written by other versions of the code."""

import sqlite3
from pathlib import Path

import pytest

from orchestrator import SCHEMA_VERSION, JobStatus, JobStore
from orchestrator.store import db_schema
from orchestrator.store import DatabaseTooNewError
from orchestrator.money.ledger import Ledger

V4 = (Path(__file__).parent / "data" / "schema_v4.sql").read_text()


@pytest.fixture
def v4(tmp_path: Path) -> Path:
    with sqlite3.connect(tmp_path / "jobs.db") as conn:
        conn.executescript(V4)
    return tmp_path / "jobs.db"


def _layout(path: Path) -> dict[str, set[tuple[str, str]]]:
    with sqlite3.connect(path) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: {(c[1], c[2]) for c in conn.execute(f"PRAGMA table_info({t})")} for t in tables}


def test_a_version_4_database_is_upgraded_and_keeps_its_jobs(v4: Path, tmp_path: Path) -> None:
    store = JobStore(v4)
    assert store.schema_version() == SCHEMA_VERSION
    assert store.get_job("ml1").archived and store.get_job("cpu1").status is JobStatus.QUEUED
    assert Ledger(store).ensure("cpu1", "ml1").budget_job_id == "ml1"
    JobStore(tmp_path / "new.db")
    assert _layout(v4) == _layout(tmp_path / "new.db")


def test_a_newer_database_is_refused(v4: Path) -> None:
    with sqlite3.connect(v4) as conn:
        conn.execute("UPDATE meta SET value='99' WHERE key='schema_version'")
    with pytest.raises(DatabaseTooNewError, match="schema version 99.*only knows up to"):
        JobStore(v4)
    assert "cpu_runs" not in _layout(v4)


def test_a_migration_that_fails_changes_nothing(v4: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def half_done(conn: sqlite3.Connection) -> None:
        conn.execute("CREATE TABLE cpu_runs (job_id TEXT)")
        raise RuntimeError("killed here")

    before = _layout(v4)
    with monkeypatch.context() as patch:
        patch.setattr(db_schema, "MIGRATIONS", [*db_schema.MIGRATIONS[:4], (5, half_done)])
        with pytest.raises(RuntimeError):
            JobStore(v4)
    assert _layout(v4) == before
    assert JobStore(v4).schema_version() == SCHEMA_VERSION

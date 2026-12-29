"""The ledger: what each CPU job's pod has cost, and until when it can still cost money.

One row per CPU job. It is written before the daemon acts, so after a crash it still says
what may be running. ``stop_at`` is the deadline the *provider* holds, never earlier than
the real one; how much longer a pod is *entitled* to run is worked out from the ledger
(``deadlines.py``) and only pushed to the provider when it is needed.
"""

from __future__ import annotations

import enum
import sqlite3
from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass, fields
from datetime import datetime, timedelta
from typing import Any, Protocol

from .budget import cost

# A pod not confirmed gone this long after its deadline is assumed to be billing still.
STOP_GRACE = timedelta(minutes=5)


class RunState(str, enum.Enum):
    """Where a CPU job's pod is. Only LIVE and CLOSING can cost money."""

    WAITING = "waiting"  # queued: nothing started, or an attempt failed before there was a pod
    LIVE = "live"        # started: a pod exists or may exist, and podctl is (or was) driving it
    CLOSING = "closing"  # the job is settled but its pod isn't confirmed gone, so it still counts
    CLOSED = "closed"    # the pod is confirmed gone


@dataclass(frozen=True)
class CpuRun:
    """One row of the ledger. A second attempt at the job reuses the row and adds to ``prior_usd``."""

    job_id: str
    budget_job_id: str | None = None      # the topmost agent, which holds the budget; None: no budget
    state: RunState = RunState.WAITING
    instance_id: str | None = None
    rate_per_hr: float | None = None      # quoted before the create, the provider's real rate after
    started_at: datetime | None = None    # just before the create call
    ended_at: datetime | None = None
    stop_at: datetime | None = None
    stop_known: bool = True               # False: a deadline change may or may not have gone through
    span_s: float | None = None           # how much time the last deadline gave it when it was set
    attempts: int = 0                     # launches so far; part of the pod's name
    failures: int = 0                     # launches in a row that failed for lack of capacity
    not_before: datetime | None = None
    prior_usd: float = 0.0                # spent by earlier attempts of the same job
    note: str | None = None               # why it waits, or what went wrong

    @property
    def is_open(self) -> bool:
        """May its pod be billing right now?"""
        return self.state in (RunState.LIVE, RunState.CLOSING)

    @property
    def pod_name(self) -> str:
        """Unique per attempt, so that a pod can be found in ``podctl ls`` without knowing its id."""
        return f"orch-{self.job_id[:12]}-{self.attempts}"

    def spent(self, now: datetime) -> float:
        """Dollars up to ``now``, earlier attempts included. Storage isn't counted."""
        if self.started_at is None or self.rate_per_hr is None:
            return self.prior_usd
        end = self.ended_at or now
        if self.stop_at is not None and self.stop_at < end <= self.stop_at + STOP_GRACE:
            end = self.stop_at  # podctl just hasn't noticed yet that the provider stopped it
        return self.prior_usd + cost(self.rate_per_hr, (end - self.started_at).total_seconds())

    def held(self, now: datetime) -> float:
        """What it can still spend before the provider stops it."""
        if not self.is_open or self.stop_at is None or self.rate_per_hr is None:
            return 0.0
        return cost(self.rate_per_hr, (self.stop_at - now).total_seconds())


class _Database(Protocol):
    def _connect(self) -> AbstractContextManager[sqlite3.Connection]: ...


_TIMES = {"started_at", "ended_at", "stop_at", "not_before"}
_COLUMNS = tuple(f.name for f in fields(CpuRun))


def _to_db(value: object) -> object:
    if isinstance(value, datetime):
        return value.isoformat()
    return value.value if isinstance(value, enum.Enum) else value


def _from_row(row: sqlite3.Row) -> CpuRun:
    values: dict[str, Any] = {c: datetime.fromisoformat(row[c]) if c in _TIMES and row[c] else row[c] for c in _COLUMNS}
    return CpuRun(**{**values, "state": RunState(row["state"]), "stop_known": bool(row["stop_known"])})


class Ledger:
    """Reads and writes the ``cpu_runs`` table. Each change is one transaction."""

    def __init__(self, store: _Database) -> None:
        self._store = store

    def _query(self, where: str, params: Iterable[object] = ()) -> list[CpuRun]:
        with self._store._connect() as conn:
            return [_from_row(r) for r in conn.execute(f"SELECT * FROM cpu_runs WHERE {where}", tuple(params))]

    def get(self, job_id: str) -> CpuRun | None:
        """The job's row. None if nobody ever tried to start the job."""
        return next(iter(self._query("job_id = ?", (job_id,))), None)

    def ensure(self, job_id: str, budget_job_id: str | None) -> CpuRun:
        """The job's row, created if there is none. An existing row keeps its budget."""
        with self._store._connect() as conn:
            conn.execute("INSERT OR IGNORE INTO cpu_runs(job_id, budget_job_id) VALUES(?, ?)", (job_id, budget_job_id))
            conn.commit()
        return self._query("job_id = ?", (job_id,))[0]

    def open_runs(self) -> list[CpuRun]:
        """Runs whose pod may be billing right now."""
        return self._query("state IN ('live', 'closing') ORDER BY started_at, job_id")

    def waiting_notes(self) -> dict[str, str]:
        """Why queued jobs haven't started, by job id."""
        return {r.job_id: r.note for r in self._query("state = 'waiting' AND note IS NOT NULL") if r.note}

    def pool(self, budget_job_id: str) -> list[CpuRun]:
        """Every run paid from this agent's budget, over or not."""
        return self._query("budget_job_id = ? ORDER BY started_at, job_id", (budget_job_id,))

    def update(self, job_id: str, **changes: object) -> CpuRun:
        """Change some columns and return the new row. Raises ``ValueError`` for an unknown column."""
        if unknown := set(changes) - set(_COLUMNS):
            raise ValueError(f"no such ledger column: {sorted(unknown)}")
        assignments = ", ".join(f"{c} = ?" for c in changes)
        with self._store._connect() as conn:
            conn.execute(f"UPDATE cpu_runs SET {assignments} WHERE job_id = ?",
                         (*(_to_db(v) for v in changes.values()), job_id))
            conn.commit()
        return self._query("job_id = ?", (job_id,))[0]

    def close(self, run: CpuRun, ended_at: datetime, note: str | None = None) -> CpuRun:
        """The pod is confirmed gone: stop counting."""
        end = max(ended_at, run.started_at) if run.started_at else ended_at
        return self.update(run.job_id, state=RunState.CLOSED, ended_at=end, stop_known=True, note=note)

    def set_aside(self, run: CpuRun, now: datetime, **changes: object) -> CpuRun:
        """Back to waiting for another attempt, keeping what this one cost."""
        return self.update(run.job_id, **{
            "state": RunState.WAITING, "prior_usd": run.spent(now), "instance_id": None, "started_at": None,
            "ended_at": None, "stop_at": None, "stop_known": True, "span_s": None, **changes})

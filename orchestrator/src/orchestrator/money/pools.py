"""Whose budget a job is charged to, and where that budget stands.

The topmost agent holds one budget for the CPU pods of its whole family. The pod the
model itself runs on is not part of it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TypedDict

from .. import settings
from .ledger import CpuRun, Ledger
from ..ml import MLJobSpec
from ..schema import Job, JobKind
from ..store import JobStore


def budget_holder(store: JobStore, job: Job) -> Job | None:
    """The topmost agent at or above ``job``; None for an operator's CPU job."""
    return next((j for j in store.lineage(job.id) if j.kind is JobKind.ML), None)


def budget_total(store: JobStore, holder: Job) -> float:
    """The agent's own budget in dollars, or the default from the settings."""
    assert isinstance(holder.spec, MLJobSpec)
    given = holder.spec.budget_usd
    return settings.get(store, "default_agent_budget_usd") if given is None else given


@dataclass(frozen=True)
class Pool:
    """One budget at one moment."""

    total: float
    runs: Sequence[CpuRun]
    now: datetime

    @property
    def spent(self) -> float:
        """Dollars spent so far by all runs, finished ones included."""
        return sum(r.spent(self.now) for r in self.runs)

    @property
    def held(self) -> float:
        """What the open pods can still spend before the provider stops them."""
        return sum(r.held(self.now) for r in self.runs)

    @property
    def free(self) -> float:
        """Neither spent nor held. Negative means the budget could be overrun."""
        return self.total - self.spent - self.held

    @property
    def open_runs(self) -> list[CpuRun]:
        """The runs whose pod may still be billing."""
        return [r for r in self.runs if r.is_open]


class BudgetInfo(TypedDict):
    """An agent family's budget in dollars."""

    total_usd: float
    spent_usd: float
    remaining_usd: float


class CostInfo(TypedDict, total=False):
    """What an agent, the UI and cloudctl are told about a job's money."""

    budget: BudgetInfo
    stops_at: str | None
    note: str  # why it waits, or what is wrong with its pod


def cost_info(store: JobStore, job: Job) -> CostInfo:
    """The budget behind a job, and for a CPU job when its pod stops and what is wrong with it.

    There is no ``budget`` for a CPU job that the operator queued."""
    info: CostInfo = {}
    ledger, now = Ledger(store), datetime.now(timezone.utc)
    if (holder := budget_holder(store, job)) is not None:
        pool = Pool(budget_total(store, holder), ledger.pool(holder.id), now)
        info["budget"] = {"total_usd": round(pool.total, 4), "spent_usd": round(pool.spent, 4),
                          "remaining_usd": round(max(0.0, pool.total - pool.spent), 4)}
    if job.kind is JobKind.CPU:
        run = ledger.get(job.id)
        info["stops_at"] = run.stop_at.isoformat() if run and run.is_open and run.stop_at else None
        if run and run.note:
            info["note"] = run.note
    return info

"""Which CPU jobs start, how many at once, and what happens without capacity."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from cpu_app import CpuApp

from orchestrator import JobStatus
from orchestrator.cpu_jobs.dispatch import MAX_FAILURES


class Clock:
    def __init__(self) -> None:
        self.now = datetime.now(timezone.utc)

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def c(tmp_path: Path) -> CpuApp:
    return CpuApp(tmp_path)


def test_launches_are_spread_out_and_capped(c: CpuApp) -> None:
    for key, value in (("launch_batch", "3"), ("max_cpu_pods", "5")):
        c.store.set_setting(key, value)
    c.podctl.hold("running")
    jobs = [c.job() for _ in range(8)]
    seen = []
    for _ in range(4):
        c.app.tick()
        seen.append(len(c.app.ledger.open_runs()))
    assert seen == [3, 5, 5, 5]
    c.podctl.release("running")
    c.tick_until(c.settled)
    assert all(c.status(j) is JobStatus.SUCCEEDED for j in jobs) and len(c.podctl.created) == 8


def test_nothing_starts_until_pod_creation_is_allowed(c: CpuApp) -> None:
    c.app.set_auto_pod_creation(False)
    job = c.job()
    c.app.tick()
    assert c.status(job) is JobStatus.QUEUED and c.podctl.calls("run") == []


@pytest.fixture
def clock(c: CpuApp) -> Clock:
    clock = Clock()
    for part in (c.app.cpu_jobs, c.app.dispatcher):
        assert part is not None
        part._clock = clock
    c.app.dispatcher._jitter = lambda: 1.0  # type: ignore[union-attr]
    return clock


def _fail_once(c: CpuApp) -> datetime:
    """Tick until an attempt has failed; returns when launches go on."""
    before = c.app.dispatcher._backoff()[0]  # type: ignore[union-attr]
    c.tick_until(lambda: c.app.dispatcher and c.app.dispatcher._backoff()[0] > before)
    return c.app.dispatcher._backoff()[1]  # type: ignore[union-attr]


def test_no_capacity_pauses_all_launches_for_longer_each_time(c: CpuApp, clock: Clock) -> None:
    c.podctl.behave(no_capacity=100)
    job = c.job()
    pauses = []
    for _ in range(MAX_FAILURES - 1):
        until = _fail_once(c)
        pauses.append((until - clock.now).total_seconds())
        run = c.app.ledger.get(job.id)
        assert run and c.status(job) is JobStatus.QUEUED and "no longer any instances" in (run.note or "")
        clock.now = until
    assert pauses == [30, 60, 120, 240, 300]
    c.tick_until(c.settled)
    assert c.status(job) is JobStatus.FAILED and "gave up after 6 attempts" in c.error(job)
    assert "no longer any instances available" in c.error(job) and c.podctl.created == []


def test_other_jobs_wait_out_the_pause_too(c: CpuApp, clock: Clock) -> None:
    c.podctl.behave(no_capacity=1)
    first = c.job()
    until = _fail_once(c)
    second = c.job()
    c.app.tick()
    assert len(c.podctl.calls("run")) == 1
    clock.now = until + timedelta(seconds=1)
    c.tick_until(c.settled)
    assert c.status(first) is c.status(second) is JobStatus.SUCCEEDED
    assert sorted(c.podctl.created) == sorted([f"orch-{first.id[:12]}-2", f"orch-{second.id[:12]}-1"])


def test_a_cancel_holds_while_waiting_for_capacity(c: CpuApp, clock: Clock) -> None:
    c.podctl.behave(no_capacity=1)
    job = c.job()
    until = _fail_once(c)
    c.app.cancel_job(job.id)
    clock.now = until + timedelta(minutes=1)
    for _ in range(3):
        c.app.tick()
    assert c.status(job) is JobStatus.CANCELLED and len(c.podctl.calls("run")) == 1


def test_a_price_that_cannot_be_read_delays_the_job(c: CpuApp, clock: Clock) -> None:
    c.podctl.behave(price_fails=1)
    job = c.job(parent=c.agent(budget_usd=1))
    for _ in range(5):
        c.app.tick()
    run = c.app.ledger.get(job.id)
    assert run and "can't get the price" in (run.note or "") and len(c.podctl.calls("price")) == 1
    clock.now += timedelta(minutes=2)
    c.tick_to(job, JobStatus.SUCCEEDED)


def test_an_operators_finished_job_can_be_queued_again_and_its_cost_adds_up(c: CpuApp) -> None:
    job = c.job()
    c.tick_until(c.settled)
    first = c.app.ledger.get(job.id)
    c.store.requeue(job.id)
    c.tick_until(lambda: c.status(job) is JobStatus.SUCCEEDED and c.settled())
    second = c.app.ledger.get(job.id)
    now = datetime.now(timezone.utc)
    assert first and second and second.attempts == 2 and second.prior_usd == first.spent(now) > 0
    assert second.spent(now) > first.spent(now)

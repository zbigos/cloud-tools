"""Budgets in motion: the rule always holds, with few provider calls.

``SimCloud.check`` runs after every call and every tick, so each of these tests also
asserts that spent + (rate x time left until the provider's deadline) never passes the budget.
"""

import random
from datetime import timedelta
from pathlib import Path

import pytest
from sim_cloud import Sim

from orchestrator import Job, JobStatus, LifetimeMode, MLJobSpec

HOUR = timedelta(hours=1)
MINUTE = timedelta(minutes=1)
Patch = pytest.MonkeyPatch


def _near(a: timedelta, b: timedelta, within: timedelta = 3 * MINUTE) -> bool:
    return abs(a - b) <= within


def test_two_pods_get_half_each_and_the_survivor_the_rest(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"s": 1.0}, budget=10)
    a, b = sim.job("s"), sim.job("s")
    sim.tick(2)
    assert _near(sim.left(a), 5 * HOUR) and _near(sim.left(b), 5 * HOUR)
    sim.finish(a)
    sim.advance(2 * HOUR)
    assert sim.cloud.count("extend") == 0  # nothing is sent just because a sibling finished
    sim.advance(9 * HOUR)
    ended = sim.pod(b).ended
    assert ended and _near(ended - sim.pod(b).started, 10 * HOUR)
    assert sim.cloud.count("extend") <= 2


def test_a_batch_finishing_early_needs_no_deadline_updates(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"s": 0.5}, budget=16)
    jobs = [sim.job("s") for _ in range(16)]  # two hours each
    sim.tick(10)
    assert len(sim.cloud.pods) == 16 and all(sim.left(j) > 1.9 * HOUR for j in jobs)
    for job in jobs:
        sim.finish(job)
        sim.advance(3 * MINUTE)
    assert all(sim.status(j) is JobStatus.SUCCEEDED for j in jobs)
    assert (sim.cloud.count("extend"), sim.cloud.count("ls"), sim.cloud.count("destroy")) == (0, 1, 0)  # ls: before the launch
    assert sim.cloud.count("price") == 1  # one shape, launched within ten minutes


def test_a_long_job_outliving_short_ones_uses_the_whole_budget(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"s": 1.0}, budget=10)
    long, *short = [sim.job("s") for _ in range(16)]
    sim.tick(10)
    for job in short:
        sim.finish(job)
        sim.advance(MINUTE)
    sim.advance(11 * HOUR)
    assert not sim.running(long) and "deadline" in sim.error(long)
    assert sim.cloud.committed() == pytest.approx(10, abs=0.05)
    assert sim.cloud.count("extend") <= 3


def test_a_gpu_pod_shortens_the_box_once_before_it_is_created(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"box": 0.06, "gpu": 1.94}, budget=5)
    box = sim.job("box")
    sim.tick(2)
    assert sim.left(box) > 80 * HOUR
    gpu = sim.job("gpu")
    sim.tick()  # SimCloud checks the rule at the create, so the shortening came first
    assert [c for c in sim.cloud.calls if c[0] == "extend"] == [("extend", "pod0")]
    assert _near(sim.left(box), 2.5 * HOUR) and _near(sim.left(gpu), 2.5 * HOUR)


def test_no_launch_if_the_shortening_fails(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"box": 0.06, "gpu": 1.94}, budget=5)
    sim.job("box")
    sim.tick(2)
    sim.cloud.failing.add("extend")
    gpu = sim.job("gpu")
    sim.tick(3)
    assert len(sim.cloud.pods) == 1 and sim.status(gpu) is JobStatus.QUEUED
    assert "could not shorten pod pod0" in sim.note(gpu)
    assert sim.cloud.count("extend") == 1  # asked again after a minute, not every tick
    sim.cloud.failing.clear()
    sim.advance(2 * MINUTE)
    assert sim.running(gpu)


def test_jobs_arriving_one_by_one_cost_about_one_call_each(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"s": 0.1}, budget=20)
    for _ in range(16):
        sim.job("s")
        sim.tick(2)
    assert len(sim.cloud.pods) == 16
    assert sim.cloud.count("extend") <= 20  # shortening everyone every time would be 120


def test_too_little_for_another_pod_waits_then_runs(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"s": 6.0}, budget=1.5)  # 15 minutes for one, 7.5 for two
    first, second = sim.job("s"), sim.job("s")
    sim.tick(2)
    assert sim.running(first) and sim.status(second) is JobStatus.QUEUED
    assert "waiting for a sibling pod to finish" in sim.note(second)
    sim.finish(first)
    sim.tick(2)
    assert sim.running(second)


def test_out_of_money_fails_with_the_numbers(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"s": 6.0, "x": None}, budget=1.5)
    first = sim.job("s")
    sim.advance(16 * MINUTE)
    assert not sim.running(first)
    second, unpriced = sim.job("s"), sim.job("x")
    sim.tick()
    assert sim.status(second) is JobStatus.FAILED and sim.status(unpriced) is JobStatus.FAILED
    assert "budget exhausted: $1.4" in sim.error(second) and "$1.50" in sim.error(second)
    assert "price of x is unknown" in sim.error(unpriced)


def test_own_time_limit_is_respected_and_its_share_goes_to_the_other(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"s": 1.0}, budget=10)
    short = sim.job("s", lifetime=LifetimeMode.TERMINATE_TIME_BOUND, lifetime_bound_s=3600)
    long = sim.job("s")
    sim.tick(2)
    assert _near(sim.left(short), HOUR) and _near(sim.left(long), 9 * HOUR)


def test_a_pod_dearer_than_quoted_is_shortened_at_once(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"s": 1.0}, budget=10)
    sim.cloud.real_rates["s"], sim.cloud.budget = 2.0, None  # over budget for a moment: nobody could know
    job = sim.job("s")
    sim.tick(2)
    sim.cloud.budget = 10
    sim.cloud.check()
    assert _near(sim.left(job), 5 * HOUR) and sim.cloud.count("extend") == 1


def test_descendants_share_the_topmost_agents_budget(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"s": 1.0}, budget=10)
    child = sim.store.create_job(MLJobSpec(prompt="p", model="m"), owner_id="o", parent_job_id=sim.agent.id)
    theirs, ours = sim.job("s", parent=child), sim.job("s")
    sim.tick(2)
    assert _near(sim.left(ours), 5 * HOUR) and _near(sim.left(theirs), 5 * HOUR)


def test_a_failed_extension_is_looked_up_and_tried_again(tmp_path: Path, monkeypatch: Patch) -> None:
    sim = Sim(tmp_path, monkeypatch, {"s": 1.0}, budget=10)
    a, b = sim.job("s"), sim.job("s")
    sim.tick(2)
    sim.finish(a)
    sim.cloud.failing.add("extend")
    sim.advance(4 * HOUR + 50 * MINUTE)
    sim.tick()
    run = sim.app.ledger.get(b.id)
    assert run and run.stop_known and run.stop_at == sim.pod(b).stop_at  # not what we asked for: what is
    assert 1 < sim.cloud.count("ls") <= 1 + sim.cloud.count("extend") <= 41  # once at launch, then once a minute
    sim.cloud.failing.clear()
    sim.advance(7 * HOUR)
    assert sim.cloud.committed() == pytest.approx(10, abs=0.05)


@pytest.mark.parametrize("seed", range(4))
def test_the_rule_holds_whatever_happens(tmp_path: Path, monkeypatch: Patch, seed: int) -> None:
    """Random jobs, endings, provider failures and daemon restarts. The checks are in SimCloud."""
    rng = random.Random(seed)
    sim = Sim(tmp_path, monkeypatch, {"a": 0.06, "b": 0.7, "c": 3.0}, budget=4)
    jobs: list[Job] = []
    for _ in range(12):
        jobs += [sim.job(rng.choice("abc")) for _ in range(rng.choice([0, 1, 3]))]
        for job in jobs:
            if sim.running(job) and rng.random() < 0.3:
                sim.finish(job)
        sim.cloud.failing = {name for name in ("extend", "ls", "price") if rng.random() < 0.2}
        if rng.random() < 0.2:
            sim.restart()
        sim.advance(rng.choice([1, 3, 8, 30]) * MINUTE)
    assert len(sim.cloud.pods) > 3 and sim.cloud.count("extend") <= 2 * len(jobs)

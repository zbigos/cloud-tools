"""The allocator: how much time each pod is entitled to."""

from datetime import datetime, timedelta, timezone

import pytest

from orchestrator.money.budget import HORIZON, Slot, allocate, cost

NOW = datetime(2026, 12, 23, tzinfo=timezone.utc)


def _hours(remaining: float, *slots: Slot) -> dict[str, float]:
    return {k: (at - NOW).total_seconds() / 3600 for k, at in allocate(remaining, slots, NOW).items()}


def _in(hours: float) -> datetime:
    return NOW + timedelta(hours=hours)


def test_two_equal_pods_share_ten_dollars() -> None:
    assert _hours(10, Slot("a", 1), Slot("b", 1)) == {"a": 5, "b": 5}


def test_the_survivor_gets_nearly_everything_when_the_other_ends_after_a_minute() -> None:
    spent = cost(1, 60) * 2
    due = allocate(10 - spent, [Slot("b", 1)], NOW + timedelta(minutes=1))
    assert abs(due["b"] - NOW - (timedelta(hours=10) - timedelta(minutes=1))) < timedelta(seconds=1)


def test_a_fat_gpu_pod_shortens_a_small_box() -> None:
    alone = _hours(5, Slot("box", 0.06))["box"]
    both = _hours(5, Slot("box", 0.06), Slot("gpu", 1.94))
    assert alone == pytest.approx(83.33, abs=0.01)
    assert both["box"] == both["gpu"] == pytest.approx(2.5)


def test_time_a_capped_pod_cannot_use_goes_to_the_others() -> None:
    assert _hours(12, Slot("a", 1, _in(2)), Slot("b", 1), Slot("c", 1)) == pytest.approx({"a": 2, "b": 5, "c": 5})


def test_caps_cascade() -> None:
    # The fair share is 4 h. What "a" leaves behind makes it 5.5 h, and that passes b's cap too.
    assert _hours(12, Slot("a", 1, _in(1)), Slot("b", 1, _in(5)), Slot("c", 1)) == pytest.approx(
        {"a": 1, "b": 5, "c": 6})


def test_a_cap_in_the_past_means_now() -> None:
    assert _hours(3, Slot("a", 1, _in(-1)), Slot("b", 1)) == pytest.approx({"a": 0, "b": 3})


def test_free_pods_run_to_the_horizon_and_cost_nothing() -> None:
    assert _hours(2, Slot("free", 0), Slot("paid", 1)) == pytest.approx(
        {"free": HORIZON.total_seconds() / 3600, "paid": 2})


@pytest.mark.parametrize("remaining", [0, -3])
def test_no_money_means_now(remaining: float) -> None:
    assert _hours(remaining, Slot("a", 1), Slot("b", 2)) == {"a": 0, "b": 0}


def test_no_pods() -> None:
    assert allocate(5, [], NOW) == {}


def test_spends_exactly_what_there_is() -> None:
    slots = [Slot(str(n), 0.1 * n, _in(n) if n % 3 == 0 else None) for n in range(12)]
    hours = _hours(7, *slots)
    assert sum(s.rate * hours[s.key] for s in slots) == pytest.approx(7)

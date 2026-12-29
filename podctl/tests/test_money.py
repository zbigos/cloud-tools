"""Price limits, ``podctl price`` and ``podctl extend --until``."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from fake_cloud import FakeCloud

from podctl.models import Kind, Shape
from podctl.providers import fake
from podctl.providers.fake import FakeProvider


def _unprice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fake, "SHAPES", [replace(s, price_per_hr=None) for s in fake.SHAPES])


@pytest.mark.parametrize("command", [["create", "--no-wait"], ["run"]])
def test_unknown_price_is_refused_when_there_is_a_limit(cloud: FakeCloud, monkeypatch: pytest.MonkeyPatch,
                                                        command: list[str]) -> None:
    _unprice(monkeypatch)
    cloud.configure(max_cost_per_hr=1.0)
    args = [*command, "--shape", "cpu-2-4", "--image", "x", "-y"]
    tail = ["--", "true"] if command == ["run"] else []
    result = cloud.cli(*args, *tail)
    assert result.exit_code == 1 and "--allow-unknown-price" in result.output and cloud.pods() == []


def test_unknown_price_can_be_allowed(cloud: FakeCloud, monkeypatch: pytest.MonkeyPatch) -> None:
    _unprice(monkeypatch)
    cloud.configure(max_cost_per_hr=1.0)
    assert cloud.cli("create", "--no-wait", "--shape", "cpu-2-4", "--image", "x", "-y",
                     "--allow-unknown-price").exit_code == 0
    assert len(cloud.pods()) == 1


@pytest.mark.parametrize("args", [["glimmer-1.5-37.2Mctx"], ["glimmer", "--shape", "gpu:big:4"]])
def test_max_price_applies_to_pinned_and_explicit_shapes(cloud: FakeCloud, monkeypatch: pytest.MonkeyPatch,
                                                         args: list[str]) -> None:
    big = Shape("fake", "gpu:big", Kind.GPU, "big", price_per_hr=Decimal("37"))
    monkeypatch.setattr(FakeProvider, "find_shape", lambda self, shape_id: big)
    result = cloud.cli("model", "up", *args, "--max-price", "1", "-y")
    assert result.exit_code == 1 and "--max-price" in result.output and cloud.pods() == []


def test_price_as_json(cloud: FakeCloud) -> None:
    known = json.loads(cloud.cli("--json", "price", "cpu-2-4").output)
    assert known == {"shape": "cpu-2-4", "known": True, "price_per_hr": 0.06, "spot_price_per_hr": None,
                     "available": True}
    unknown = json.loads(cloud.cli("--json", "price", "nope").output)
    assert unknown["known"] is False and unknown["price_per_hr"] is None


@pytest.mark.parametrize("hours", [0.5, 5.0])
def test_extend_until_moves_the_stop_both_ways(cloud: FakeCloud, hours: float) -> None:
    cloud.cli("create", "--no-wait", "--shape", "cpu-2-4", "--image", "x", "-y", "--max-runtime", "2h")
    pod = cloud.pods()[0]["id"]
    target = datetime.now(timezone.utc) + timedelta(hours=hours)
    result = cloud.cli("--json", "extend", pod, "--until", target.isoformat(), "-y")
    assert result.exit_code == 0, result.output
    assert datetime.fromisoformat(json.loads(result.output)["stop_at"]) == target
    assert datetime.fromisoformat(cloud.pods()[0]["stop_at"]) == target


@pytest.mark.parametrize("until", ["2020-01-01T00:00:00Z", "2099-01-01T00:00:00", "tomorrow"])
def test_extend_until_refuses_times_that_make_no_sense(cloud: FakeCloud, until: str) -> None:
    cloud.cli("create", "--no-wait", "--shape", "cpu-2-4", "--image", "x", "-y", "--max-runtime", "2h")
    before = cloud.pods()
    assert cloud.cli("extend", before[0]["id"], "--until", until, "-y").exit_code == 2
    assert cloud.pods() == before

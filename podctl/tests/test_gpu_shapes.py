"""Which GPU a model gets: picking, pinned shapes, and RunPod's per-cloud GPU limits."""

from decimal import Decimal

import pytest
import responses

from podctl.credentials import CredentialResolver, EnvSource
from podctl.models import Kind, Shape
from podctl.providers.fake import FakeProvider
from podctl.providers.runpod import API_BASE, RunPodProvider
from podctl.serving.gpu_shapes import gpu_shape_id, pick_gpu_shape, resolve_shape
from podctl.serving.presets import PRESETS


class StubProvider(FakeProvider):
    """Offers exactly the given shapes."""

    def __init__(self, shapes: list[Shape]) -> None:
        super().__init__(CredentialResolver([]))
        self._s = shapes

    def list_shapes(self, kind: Kind | None = None) -> list[Shape]:
        return [s for s in self._s if kind is None or s.kind is kind]


def gpu(id: str, mem: int, price: str, avail: bool = True, max_count: int = 8) -> Shape:
    return Shape("x", f"gpu:{id}", Kind.GPU, id, gpu_type=id, gpu_count=1, gpu_memory_gb=mem,
                 price_per_hr=Decimal(price), available=avail, extra={"max_count": max_count})


def test_pick_gpu_shape() -> None:
    p = StubProvider([gpu("A40", 48, "0.40"), gpu("H100", 80, "2.69"), gpu("A100", 80, "1.64"),
                      gpu("H200", 141, "3.99"), gpu("B200", 180, "5.99", avail=False)])
    s, n = pick_gpu_shape(p, 80)
    assert (s.gpu_type, n) == ("A100", 1)
    s, n = pick_gpu_shape(p, 1100)
    assert (s.gpu_type, n) == ("H200", 8)  # 8x141; B200 unavailable; A100x8=640 too small
    s, n = pick_gpu_shape(p, 90)
    assert (s.gpu_type, n) == ("H200", 1)  # single GPU preferred over 2x A40, even if pricier
    s, n = pick_gpu_shape(p, 90, max_price=Decimal("1.00"))
    assert (s.gpu_type, n) == ("A40", 2)  # ...unless the price cap rules it out
    assert gpu_shape_id(s, n) == "gpu:A40:2"
    with pytest.raises(Exception, match="no available GPU"):
        pick_gpu_shape(p, 80, max_price=Decimal("0.50"))


def test_resolve_shape_prefers_pinned_shape_under_auto() -> None:
    p = StubProvider([gpu("A40", 48, "0.40"), gpu("H100", 80, "2.69")])
    preset = PRESETS["glimmer-1.5-720kctx"]
    assert resolve_shape(p, preset, "auto") == ("gpu:NVIDIA L40S", 1)  # pinned, not cheapest fit
    assert resolve_shape(p, preset, "gpu:NVIDIA H100:2") == ("gpu:NVIDIA H100:2", 2)  # explicit wins
    assert resolve_shape(p, PRESETS["glimmer-1.5"], "auto") == ("gpu:A40", 1)  # unpinned: auto-pick
    assert resolve_shape(p, PRESETS["glimmer-1.5-18.2Mctx"], "auto") == ("gpu:NVIDIA B300 SXM6 AC:2", 2)
    assert resolve_shape(p, PRESETS["glimmer-1.5-37.2Mctx"], "auto") == ("gpu:NVIDIA B300 SXM6 AC:4", 4)


@responses.activate
def test_runpod_gpu_catalog_feeds_picker() -> None:
    responses.get(f"{API_BASE}/catalog/cpus", json={"cpus": []})
    responses.get(f"{API_BASE}/catalog/gpus", json={"gpus": [
        {"id": "NVIDIA A100 80GB PCIe", "name": "A100 80GB", "memory": 80, "price": {"secure": 1.64},
         "availability": "HIGH", "maxCount": {"secure": 8, "community": 8}},
        {"id": "NVIDIA L40S", "name": "L40S", "memory": 48, "price": {"secure": 0.86}, "availability": "LOW", "maxCount": {"secure": 1, "community": 2}}]})
    rp = RunPodProvider(CredentialResolver([EnvSource({"RUNPOD_READ_KEY": "r"})]))
    s, n = pick_gpu_shape(rp, PRESETS["glimmer"].vram_gb)
    assert gpu_shape_id(s, n) == "gpu:NVIDIA A100 80GB PCIe"
    s, n = pick_gpu_shape(rp, PRESETS["glimmer-fp8"].vram_gb)
    assert gpu_shape_id(s, n) == "gpu:NVIDIA L40S"
    assert rp.http_url(type("I", (), {"id": "abc"})(), 8000) == "https://abc-8000.proxy.runpod.net"
    s, n = pick_gpu_shape(rp, 90)  # L40S capped at 1 in SECURE -> 2x A100 (160GB) fits instead
    assert gpu_shape_id(s, n) == "gpu:NVIDIA A100 80GB PCIe:2"

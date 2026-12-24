"""Which GPU, and how many of them, a model gets."""

from __future__ import annotations

from decimal import Decimal

from ..models import Kind, Shape
from ..providers.base import Provider, ProviderError
from .presets import ModelPreset


def pick_gpu_shape(provider: Provider, vram_gb: int, max_price: Decimal | None = None) -> tuple[Shape, int]:
    """Fewest GPUs (1/2/4/8) with enough total memory, then cheapest. Fewer GPUs
    means less tensor-parallel overhead and fewer things to go wrong; pass an
    explicit --shape to override."""
    cands: list[tuple[int, Decimal, Shape]] = []
    for s in provider.list_shapes(Kind.GPU):
        if s.available is False or not s.gpu_memory_gb or s.price_per_hr is None:
            continue
        max_count = int(s.extra.get("max_count") or 8)
        n = next((n for n in (1, 2, 4, 8) if n <= max_count and s.gpu_memory_gb * n >= vram_gb), None)
        if n is None:
            continue
        price = s.price_per_hr * n
        if max_price is None or price <= max_price:
            cands.append((n, price, s))
    if not cands:
        raise ProviderError(f"no available GPU shape with >= {vram_gb} GB total"
                            + (f" under ${max_price}/hr" if max_price is not None else ""))
    n, _, s = min(cands, key=lambda c: (c[0], c[1]))
    return s, n


def gpu_shape_id(shape: Shape, count: int) -> str:
    """The id to pass to ``create``: with ``:<count>`` if there is more than one GPU."""
    return shape.id if count == 1 else f"{shape.id}:{count}"


def _shape_count(shape_id: str) -> int:
    """GPUs in a shape id: 4 for ``gpu:<id>:4``, else 1."""
    return int(shape_id.rsplit(":", 1)[1]) if shape_id.count(":") >= 2 and shape_id.rsplit(":", 1)[1].isdigit() else 1


def resolve_shape(provider: Provider, preset: ModelPreset, shape: str,
                  max_price: Decimal | None = None) -> tuple[str, int]:
    """(shape_id, gpu_count) for `model up`: an explicit --shape wins; with
    `--shape auto`, a preset's pinned `shape` wins over picking; otherwise
    pick the fewest, cheapest GPU(s) that fit preset.vram_gb."""
    if shape != "auto":
        return shape, _shape_count(shape)
    if preset.shape:
        return preset.shape, _shape_count(preset.shape)
    s, n = pick_gpu_shape(provider, preset.vram_gb, max_price)
    return gpu_shape_id(s, n), n

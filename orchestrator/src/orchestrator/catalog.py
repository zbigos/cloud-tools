"""Best-effort model/shape/price knowledge for the daemon.

The orchestrator stays standalone (no podctl import), so this is a small
local catalogue mirroring ``podctl``'s ``presets.json``: which shape a
model preset normally runs on, how many jobs it serves at once
(``--parallel`` slots), and the hourly rate used only for the UI's cost
display. Rates are the last prices seen in the live RunPod catalogue;
treat them as estimates — an unknown shape shows no cost rather than a
made-up number. The kick-off form lets the operator override the shape.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelInfo:
    """How a model preset is normally served."""

    model: str
    shape: str        # default provider shape id
    max_jobs: int     # serving slots (--parallel) a pod serves at once


MODELS: dict[str, ModelInfo] = {
    # Base glimmer-1.5 has no pinned shape in podctl; 32 GB -> A40, the
    # single non-terminating chat pod in the usual setup.
    "glimmer-1.5": ModelInfo("glimmer-1.5", "gpu:NVIDIA A40", 2),
    "glimmer-1.5-720kctx": ModelInfo("glimmer-1.5-720kctx", "gpu:NVIDIA L40S", 2),
    "glimmer-1.5-1.8Mctx": ModelInfo("glimmer-1.5-1.8Mctx", "gpu:NVIDIA A100 80GB PCIe", 4),
    "glimmer-1.5-8.7Mctx": ModelInfo("glimmer-1.5-8.7Mctx", "gpu:NVIDIA B300 SXM6 AC", 4),
    "glimmer-1.5-18.2Mctx": ModelInfo("glimmer-1.5-18.2Mctx", "gpu:NVIDIA B300 SXM6 AC:2", 8),
    "glimmer-1.5-37.2Mctx": ModelInfo("glimmer-1.5-37.2Mctx", "gpu:NVIDIA B300 SXM6 AC:4", 8),
    "glimmer-1.5-abliterated": ModelInfo("glimmer-1.5-abliterated", "gpu:NVIDIA A40", 2),
    "glimmer-1.5-abliterated-720kctx": ModelInfo("glimmer-1.5-abliterated-720kctx", "gpu:NVIDIA L40S", 2),
    "glimmer-1.5-abliterated-1.8Mctx": ModelInfo("glimmer-1.5-abliterated-1.8Mctx", "gpu:NVIDIA A100 80GB PCIe", 4),
}

# (substring of the shape id, $/hour). First match wins; :N suffixes are
# handled by counting GPUs in the shape id.
_SHAPE_RATES: tuple[tuple[str, float], ...] = (
    ("B300", 9.29),
    ("B200", 8.99),
    ("A100 80", 2.09),
    ("L40S", 1.09),
    ("A40", 0.59),
)


def shape_rate_per_hr(shape: str | None) -> float | None:
    """Hourly rate for a shape id, scaled by the ``:N`` GPU count."""
    if not shape:
        return None
    # A shape id may end in ":N" for N GPUs, but some names contain a
    # colon in a different sense; only treat a trailing :<int> as a count.
    base, _, count = shape.rpartition(":")
    try:
        n = int(count) if count else 1
    except ValueError:
        base, n = shape, 1
    for needle, rate in _SHAPE_RATES:
        if needle in base:
            return rate * n
    return None

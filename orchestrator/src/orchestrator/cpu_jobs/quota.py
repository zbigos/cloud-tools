"""How much of the provider account's limits is in use, and whether another job fits.

RunPod caps the vCPUs of all running CPU pods together, and the GPUs of all running pods. The
vCPUs of a GPU pod don't count. The limits are for the account, so pods that somebody else
started count as well.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from ..money.ledger import CpuRun
from .discover import ExternalPod

VCPUS, GPUS = "vCPUs", "GPUs"
LIMITS = {VCPUS: "max_vcpus", GPUS: "max_gpus"}  # and the settings that hold them

_GPU_SHAPE = re.compile(r"gpu:.+?(?::(\d+))?")
_CPU_SHAPE = re.compile(r"\w+-(\d+)")


def needs(shape: str) -> tuple[str, int] | None:
    """What a pod of this shape takes: ``cpu3c-8`` is 8 vCPUs, ``gpu:NVIDIA A40:2`` is 2 GPUs.
    None if the shape has another form; podctl decides what to do with it."""
    if match := _GPU_SHAPE.fullmatch(shape):
        return GPUS, int(match[1] or 1)
    if match := _CPU_SHAPE.fullmatch(shape):
        return VCPUS, int(match[1])
    return None


class Quota:
    """The account's limits during one round of launches."""

    def __init__(self, limits: dict[str, int], pods: Iterable[ExternalPod], runs: Iterable[tuple[CpuRun, str]]) -> None:
        """``pods`` is what the provider lists. ``runs`` are our open runs with their shapes: a pod
        that was only just asked for isn't listed yet."""
        self._limits = limits
        self._used: Counter[str] = Counter()
        self._promised: Counter[str] = Counter()
        listed: set[str] = set()
        for pod in pods:
            listed |= {pod.instance_id, pod.name}
            if pod.status != "stopped":
                self.take(pod.shape)
        for run, shape in runs:
            if run.instance_id not in listed and run.pod_name not in listed:
                self.take(shape)

    def take(self, shape: str) -> None:
        """A pod of this shape exists now."""
        if need := needs(shape):
            self._used[need[0]] += need[1]

    def promise(self, shape: str) -> None:
        """Keep younger jobs from taking what this waiting job needs, or a big one never gets its turn."""
        if need := needs(shape):
            self._promised[need[0]] += need[1]

    def never(self, shape: str) -> str | None:
        """Why a pod of this shape can't start even in an empty account, if so."""
        if (need := needs(shape)) is None or need[1] <= self._limits[need[0]]:
            return None
        what, count = need
        return f"{shape} needs {count} {what}, and the account's limit is {self._limits[what]} ({LIMITS[what]})"

    def wait(self, shape: str) -> str | None:
        """Why a pod of this shape has to wait, if it does."""
        if (need := needs(shape)) is None:
            return None
        what, count = need
        used, promised, limit = self._used[what], self._promised[what], self._limits[what]
        if used + promised + count <= limit:
            return None
        older = f", and older jobs wait for {promised}" if promised else ""
        return f"waiting for {what}: needs {count}, but {used} of {limit} are in use{older}"

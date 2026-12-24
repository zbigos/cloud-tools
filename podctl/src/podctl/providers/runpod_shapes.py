"""RunPod's catalog as :class:`Shape` objects."""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
from typing import Any

from ..models import Kind, Shape

_AVAIL = {"NONE": False, "LOW": True, "MEDIUM": True, "HIGH": True}


def to_decimal(v: Any) -> Decimal | None:
    """Goes through ``str``, so that a price of 0.1 stays 0.1."""
    return None if v is None else Decimal(str(v))


def _pow2_range(lo: int, hi: int) -> Iterator[int]:
    """2, 4, 8, ... between ``lo`` and ``hi``, both included."""
    n = 2
    while n <= hi:
        if n >= lo:
            yield n
        n *= 2


def cpu_shapes(data: dict[str, Any]) -> list[Shape]:
    """One shape per vCPU count (powers of two) of every CPU flavor in ``/catalog/cpus``."""
    out = []
    for c in data.get("cpus", []):
        vmin = int((c.get("vcpu") or {}).get("min") or 2)
        vmax = int((c.get("vcpu") or {}).get("max") or vmin)
        per_vcpu = to_decimal((c.get("price") or {}).get("securePerVcpu"))
        ram = c.get("ramGbPerVcpu")
        avail = _AVAIL.get(str(c.get("availability", "")).upper())
        for n in _pow2_range(vmin, vmax):
            out.append(Shape(
                provider="runpod", id=f"{c['id']}-{n}", kind=Kind.CPU,
                name=f"{c.get('name') or c['id']} {n} vCPU",
                vcpus=n, memory_gb=(ram * n) if ram is not None else None,
                price_per_hr=(per_vcpu * n) if per_vcpu is not None else None,
                available=avail,
                extra={"flavor": c["id"], "vcpu_count": n, "group": c.get("group"),
                       "max_disk_gb": (c.get("maxContainerDiskGbPerVcpu") or 0) * n or None,
                       "data_centers": c.get("dataCenters")},
            ))
    return out


def gpu_shapes(data: dict[str, Any], cloud: str) -> list[Shape]:
    """One shape per GPU type in ``/catalog/gpus``, for a single card, at the price of ``cloud``
    (of the other cloud if that one has none). ``extra["max_count"]`` says how many fit in one pod."""
    out = []
    for g in data.get("gpus", []):
        price = g.get("price") or {}
        secure, community = to_decimal(price.get("secure")), to_decimal(price.get("community"))
        p = secure if cloud == "SECURE" else community
        mc = g.get("maxCount")
        if isinstance(mc, dict):  # v2 quotes it per cloud: {"secure": 8, "community": 4}
            mc = mc.get("secure" if cloud == "SECURE" else "community")
        out.append(Shape(
            provider="runpod", id=f"gpu:{g['id']}", kind=Kind.GPU, name=g.get("name") or g["id"],
            vcpus=g.get("minVcpuCount"), memory_gb=g.get("minRam"),
            gpu_type=g["id"], gpu_count=1, gpu_memory_gb=g.get("memory"),
            price_per_hr=p if p is not None else (secure or community),
            available=_AVAIL.get(str(g.get("availability", "")).upper()),
            extra={"secure_price": secure, "community_price": community, "max_count": mc,
                   "cuda": g.get("cudaVersions")},
        ))
    return out

"""RunPod's pods: its JSON as an :class:`Instance`, and an :class:`InstanceSpec` as its JSON."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from ..models import Instance, InstanceSpec, Shape, SSHInfo, Status
from ..pod_scripts import REMOTE_WORKDIR, ssh_bootstrap_cmd
from .base import ProviderError, unique_name
from .runpod_shapes import to_decimal

_STATUS = {
    "PROVISIONING": Status.PENDING,
    "STARTING": Status.PENDING,
    "RUNNING": Status.RUNNING,
    "EXITED": Status.STOPPED,
    "ERROR": Status.UNKNOWN,
    "TERMINATED": Status.TERMINATED,
}


def _parse_ts(v: str | None) -> datetime | None:
    """None for a missing or unreadable time."""
    if not v:
        return None
    try:
        return datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return None


def to_instance(p: dict[str, Any]) -> Instance:
    """Map one pod of an API answer. An unknown status becomes UNKNOWN, with the original in ``raw_status``."""
    raw = p.get("status") or p.get("desiredStatus")
    cpu, gpu = p.get("cpu") or {}, p.get("gpu") or {}
    if cpu:
        shape, vcpus, mem, gcount = f"{cpu.get('id')}-{cpu.get('vcpuCount')}", cpu.get("vcpuCount"), cpu.get("memory"), 0
    elif gpu:
        gcount = gpu.get("count", 1)
        shape = f"gpu:{gpu.get('id')}" + (f":{gcount}" if gcount != 1 else "")
        vcpus, mem = gpu.get("vcpuCount"), gpu.get("memory")
    else:
        shape, vcpus, mem, gcount = None, None, None, 0
    direct = (p.get("ssh") or {}).get("direct") or {}
    ssh = None
    if direct.get("host") and direct.get("port"):
        ssh = SSHInfo(direct["host"], int(direct["port"]), direct.get("username") or "root")
    return Instance(
        provider="runpod", id=p["id"], name=p.get("name", ""), status=_STATUS.get(str(raw).upper(), Status.UNKNOWN),
        raw_status=raw, shape=shape, image=p.get("image"), vcpus=vcpus, memory_gb=mem, gpu_count=gcount,
        cost_per_hr=to_decimal(p.get("cost")), created_at=_parse_ts(p.get("createdAt")),
        stop_at=_parse_ts(p.get("stopAt")), ssh=ssh,
        extra={k: p.get(k) for k in ("dataCenterId", "cloud", "stopAt", "startedAt", "disk", "ports", "actions", "ssh")
               if p.get(k) is not None},
    )


def create_body(spec: InstanceSpec, *, cloud: str, shapes: list[Shape]) -> dict[str, Any]:
    """The body of ``POST /pods``. Pure function of its arguments (no network)."""
    if spec.spot:
        raise ProviderError("runpod v2 API has no spot/interruptible pods")
    body: dict[str, Any] = {
        "name": spec.name or unique_name(),
        "image": spec.image,
        "cloud": spec.provider_options.get("cloud", cloud),
        "disk": spec.disk_gb,
        "ports": list(spec.ports),
        "env": dict(spec.env),
    }
    sid = spec.shape
    if sid.startswith("gpu:"):
        base, _, cnt = sid[4:].rpartition(":")
        gid, count = (base, int(cnt)) if base and cnt.isdigit() else (sid[4:], 1)
        body["gpu"] = {"id": gid, "count": count}
    else:
        shape = next((s for s in shapes if s.id == sid), None)
        if shape:
            flavor, n = shape.extra["flavor"], shape.extra["vcpu_count"]
        else:
            flavor, _, n = sid.rpartition("-")
            if not flavor or not n.isdigit():
                raise ProviderError(f"bad CPU shape {sid!r}; expected <flavor>-<vcpus>, e.g. cpu3c-2")
            n = int(n)
        if n < 2 or n & (n - 1):
            raise ProviderError(f"vCPU count must be a power of two >= 2, got {n}")
        body["cpu"] = {"id": flavor, "vcpuCount": n}
    if spec.volumes:
        kinds = spec.provider_options.get("volume_kinds", {})
        mounts: dict[str, list[dict[str, str]]] = {}
        for vid, path in spec.volumes:
            k = kinds.get(vid, "network")  # network: pod must be in the volume's DC; global: any DC
            mounts.setdefault(k, []).append({"volumeId": vid, "path": path})
        if len(mounts.get("global", [])) > 1:
            raise ProviderError("a pod can mount at most one global volume")
        body["mounts"] = mounts
    if spec.region:
        body["dataCenterIds"] = [r.strip() for r in spec.region.split(",")]
    if spec.max_runtime_s:
        stop_at = datetime.now(timezone.utc) + timedelta(seconds=spec.max_runtime_s)
        body["stopAt"] = stop_at.strftime("%Y-%m-%dT%H:%M:%SZ")

    bootstrap = spec.provider_options.get("bootstrap_ssh")
    if bootstrap is None:  # RunPod's own images manage sshd themselves
        bootstrap = not spec.image.startswith("runpod/")
    if spec.ssh_public_key:
        body["env"]["PUBLIC_KEY"] = spec.ssh_public_key
        if "22/tcp" not in body["ports"]:
            body["ports"].append("22/tcp")
    if spec.start_cmd:
        body["entrypoint"] = list(spec.start_cmd)
    elif bootstrap and spec.ssh_public_key:
        body["entrypoint"] = ssh_bootstrap_cmd()
        body["env"]["PODCTL_WORKDIR"] = REMOTE_WORKDIR
    elif spec.ssh_public_key:
        body["startSsh"] = True
    body.update(spec.provider_options.get("raw", {}))  # escape hatch for any v2 field
    return body

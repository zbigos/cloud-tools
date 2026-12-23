"""RunPod, via the v2 REST API (https://api.runpod.io/v2).

v1 (rest.runpod.io/v1) was deprecated with retirement on 2026-11-15, and
GraphQL isn't needed: v2 has catalog and billing endpoints.

Shape ids:
  CPU:  ``<flavor>-<vcpus>``      e.g. ``cpu3c-2``, ``cpu5c-8``  (vcpus: power of 2, >= 2)
  GPU:  ``gpu:<gpu id>[:<count>]`` e.g. ``gpu:NVIDIA GeForce RTX 4090:2``

Key scopes used: catalog:read, billing:read, pods:read (read key) and
pods:write (write key).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from ..credentials import Scope
from ..http import HTTPClient
from ..models import Balance, Instance, InstanceSpec, Kind, Shape, SSHInfo, Status
from . import register
from .base import NotFound, OutcomeUnknown, Provider, ProviderError, unique_name

log = logging.getLogger(__name__)

API_BASE = "https://api.runpod.io/v2"

_STATUS = {
    "PROVISIONING": Status.PENDING,
    "STARTING": Status.PENDING,
    "RUNNING": Status.RUNNING,
    "EXITED": Status.STOPPED,
    "ERROR": Status.UNKNOWN,
    "TERMINATED": Status.TERMINATED,
}
_AVAIL = {"NONE": False, "LOW": True, "MEDIUM": True, "HIGH": True}


def _dec(v) -> Decimal | None:
    return None if v is None else Decimal(str(v))


def _pow2_range(lo: int, hi: int):
    n = 2
    while n <= hi:
        if n >= lo:
            yield n
        n *= 2


def _parse_ts(v: str | None) -> datetime | None:
    if not v:
        return None
    try:
        return datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return None


@register
class RunPodProvider(Provider):
    name = "runpod"
    default_image = "python:3.12-slim"

    def __init__(self, resolver, settings=None, http: HTTPClient | None = None):
        super().__init__(resolver, settings)
        self.http = http or HTTPClient(self.settings.get("api_base", API_BASE))
        self.cloud = self.settings.get("cloud", "SECURE")
        self.default_image = self.settings.get("default_image", self.default_image)
        self._shape_cache: list[Shape] | None = None

    # -- plumbing -----------------------------------------------------------
    def _get(self, path: str, **params) -> Any:
        return self.http.request("GET", path, secret=self.credential(Scope.READ),
                                 params={k: v for k, v in params.items() if v is not None} or None)

    def _write(self, method: str, path: str, json: Any = None) -> Any:
        return self.http.request(method, path, secret=self.credential(Scope.WRITE), json=json)

    # -- shapes -------------------------------------------------------------
    def list_shapes(self, kind: Kind | None = None) -> list[Shape]:
        if self._shape_cache is None:
            self._shape_cache = self._cpu_shapes() + self._gpu_shapes()
        return [s for s in self._shape_cache if kind is None or s.kind is kind]

    def _cpu_shapes(self) -> list[Shape]:
        data = self._get("/catalog/cpus", include="AVAILABILITY", product="POD")
        out = []
        for c in data.get("cpus", []):
            vmin = int((c.get("vcpu") or {}).get("min") or 2)
            vmax = int((c.get("vcpu") or {}).get("max") or vmin)
            per_vcpu = _dec((c.get("price") or {}).get("securePerVcpu"))
            ram = c.get("ramGbPerVcpu")
            avail = _AVAIL.get(str(c.get("availability", "")).upper())
            for n in _pow2_range(vmin, vmax):
                out.append(Shape(
                    provider=self.name, id=f"{c['id']}-{n}", kind=Kind.CPU,
                    name=f"{c.get('name') or c['id']} {n} vCPU",
                    vcpus=n, memory_gb=(ram * n) if ram is not None else None,
                    price_per_hr=(per_vcpu * n) if per_vcpu is not None else None,
                    available=avail,
                    extra={"flavor": c["id"], "vcpu_count": n, "group": c.get("group"),
                           "max_disk_gb": (c.get("maxContainerDiskGbPerVcpu") or 0) * n or None,
                           "data_centers": c.get("dataCenters")},
                ))
        return out

    def _gpu_shapes(self) -> list[Shape]:
        data = self._get("/catalog/gpus", include="AVAILABILITY", product="POD")
        out = []
        for g in data.get("gpus", []):
            price = g.get("price") or {}
            secure, community = _dec(price.get("secure")), _dec(price.get("community"))
            p = secure if self.cloud == "SECURE" else community
            mc = g.get("maxCount")
            if isinstance(mc, dict):  # v2 quotes it per cloud: {"secure": 8, "community": 4}
                mc = mc.get("secure" if self.cloud == "SECURE" else "community")
            out.append(Shape(
                provider=self.name, id=f"gpu:{g['id']}", kind=Kind.GPU, name=g.get("name") or g["id"],
                vcpus=g.get("minVcpuCount"), memory_gb=g.get("minRam"),
                gpu_type=g["id"], gpu_count=1, gpu_memory_gb=g.get("memory"),
                price_per_hr=p if p is not None else (secure or community),
                available=_AVAIL.get(str(g.get("availability", "")).upper()),
                extra={"secure_price": secure, "community_price": community, "max_count": mc,
                       "cuda": g.get("cudaVersions")},
            ))
        return out

    def find_shape(self, shape_id: str) -> Shape | None:
        if shape_id.startswith("gpu:"):
            base, _, cnt = shape_id[4:].rpartition(":")
            gid, count = (base, int(cnt)) if base and cnt.isdigit() else (shape_id[4:], 1)
            s = next((s for s in self.list_shapes(Kind.GPU) if s.gpu_type == gid), None)
            if s and count != 1 and s.price_per_hr is not None:
                from dataclasses import replace
                s = replace(s, id=shape_id, gpu_count=count, price_per_hr=s.price_per_hr * count)
            return s
        return super().find_shape(shape_id)

    # -- instances ----------------------------------------------------------
    def _to_instance(self, p: dict) -> Instance:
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
            provider=self.name, id=p["id"], name=p.get("name", ""), status=_STATUS.get(str(raw).upper(), Status.UNKNOWN),
            raw_status=raw, shape=shape, image=p.get("image"), vcpus=vcpus, memory_gb=mem, gpu_count=gcount,
            cost_per_hr=_dec(p.get("cost")), created_at=_parse_ts(p.get("createdAt")),
            stop_at=_parse_ts(p.get("stopAt")), ssh=ssh,
            extra={k: p.get(k) for k in ("dataCenterId", "cloud", "stopAt", "startedAt", "disk", "ports", "actions", "ssh")
                   if p.get(k) is not None},
        )

    def list_instances(self) -> list[Instance]:
        out, cursor = [], None
        while True:
            data = self._get("/pods", cursor=cursor)
            out += [self._to_instance(p) for p in data.get("pods", [])]
            pg = data.get("pagination") or {}
            if not pg.get("hasNextPage") or not pg.get("nextCursor"):
                return out
            cursor = pg["nextCursor"]

    def get_instance(self, instance_id: str) -> Instance:
        return self._to_instance(self._get(f"/pods/{instance_id}"))

    def balance(self) -> Balance:
        b = self._get("/billing/balance")
        try:
            spend = sum((i.cost_per_hr or Decimal(0) for i in self.list_instances()
                         if i.status in (Status.RUNNING, Status.PENDING)), Decimal(0))
        except ProviderError as e:  # key may have billing:read but not pods:read
            log.info("couldn't list pods for burn rate: %s", e)
            spend = Decimal(0)
        return Balance(self.name, _dec(b.get("balanceAmount")) or Decimal(0), spend_per_hr=spend)

    # -- create / destroy ---------------------------------------------------
    def build_create_body(self, spec: InstanceSpec) -> dict[str, Any]:
        """Pure function of the spec (no network), so it's unit-testable."""
        if spec.spot:
            raise ProviderError("runpod v2 API has no spot/interruptible pods")
        body: dict[str, Any] = {
            "name": spec.name or unique_name(),
            "image": spec.image,
            "cloud": spec.provider_options.get("cloud", self.cloud),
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
            shape = next((s for s in (self._shape_cache or []) if s.id == sid), None)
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
            mounts: dict[str, list] = {}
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
            from ..workload import REMOTE_WORKDIR, ssh_bootstrap_cmd
            body["entrypoint"] = ssh_bootstrap_cmd()
            body["env"]["PODCTL_WORKDIR"] = REMOTE_WORKDIR
        elif spec.ssh_public_key:
            body["startSsh"] = True
        body.update(spec.provider_options.get("raw", {}))  # escape hatch for any v2 field
        return body

    # -- volumes (network = per data center, global = usage-billed, any DC) ---
    def _paged(self, path: str, key: str) -> list[dict]:
        out, cursor = [], None
        while True:
            data = self._get(path, cursor=cursor)
            out += data.get(key, [])
            pg = data.get("pagination") or {}
            if not pg.get("hasNextPage") or not pg.get("nextCursor"):
                return out
            cursor = pg["nextCursor"]

    def list_volumes(self) -> list[dict]:
        """All network + global volumes, each tagged with ``kind``."""
        out = [{**v, "kind": "network"} for v in self._paged("/network-volumes", "networkVolumes")]
        try:
            out += [{**v, "kind": "global"} for v in self._paged("/global-volumes", "globalVolumes")]
        except ProviderError as e:
            log.info("couldn't list global volumes: %s", e)
        return out

    def resolve_volume(self, ref: str) -> dict:
        """Accept a volume id or name (network or global)."""
        vols = self.list_volumes()
        hits = [v for v in vols if v.get("id") == ref] or [v for v in vols if v.get("name") == ref]
        if not hits:
            have = ", ".join(f"{v.get('name')} ({v['kind']} {v.get('id')})" for v in vols) or "none"
            raise ProviderError(f"no network or global volume with id or name {ref!r}; this key sees: {have}")
        if len(hits) > 1:
            raise ProviderError(f"volume name {ref!r} is ambiguous: {[v['id'] for v in hits]}; use the id")
        return hits[0]

    def _resolve_volumes(self, spec: InstanceSpec) -> None:
        """Names -> ids; pin the pod to the network volumes' data center (RunPod requires it)."""
        if not spec.volumes:
            return
        resolved, dcs, kinds = [], set(), {}
        for ref, path in spec.volumes:
            v = self.resolve_volume(ref)
            resolved.append((v["id"], path))
            kinds[v["id"]] = v["kind"]
            if v["kind"] == "network":
                dcs.add(v["dataCenter"])
        spec.volumes = resolved
        spec.provider_options["volume_kinds"] = kinds
        if not dcs:
            return
        if len(dcs) > 1:
            raise ProviderError(f"network volumes are in different data centers {sorted(dcs)}; a pod can only use one")
        dc = dcs.pop()
        if spec.region and dc not in spec.region.split(","):
            raise ProviderError(f"volume is in {dc} but --region is {spec.region}")
        spec.region = dc

    def create_instance(self, spec: InstanceSpec) -> Instance:
        self._resolve_volumes(spec)
        if spec.shape[:4] != "gpu:" and self._shape_cache is None:
            try:
                self.list_shapes()
            except ProviderError:
                pass
        spec.name = spec.name or unique_name()  # known before the call, so a lost answer can be looked up
        since = datetime.now(timezone.utc)
        try:
            res = self._write("POST", "/pods", self.build_create_body(spec))
            if not isinstance(res, dict) or "id" not in res:
                raise OutcomeUnknown(f"unexpected create response: {str(res)[:300]}")
        except OutcomeUnknown:
            if (found := self.recover_create(spec.name, since)) is None:
                raise
            log.warning("the create call failed but pod %s exists; carrying on with it", found.id)
            return found
        return self._to_instance(res)

    def destroy_instance(self, instance_id: str) -> None:
        try:
            self._write("DELETE", f"/pods/{instance_id}")
        except NotFound:
            pass  # already gone: destroy is idempotent

    def http_url(self, inst: Instance, port: int) -> str:
        """RunPod's HTTPS proxy for an exposed ``<port>/http`` (public; ~100s idle timeout per request)."""
        return f"https://{inst.id}-{port}.proxy.runpod.net"

    def set_auto_stop(self, instance_id: str, at: datetime | None) -> Instance:
        """PATCH stopAt (None clears it). RunPod rejects this on a stopped pod."""
        val = at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if at else None
        return self._to_instance(self._write("PATCH", f"/pods/{instance_id}", {"stopAt": val}))

    def stop_instance(self, instance_id: str) -> None:
        self._write("POST", f"/pods/{instance_id}/action", {"action": "stop"})

    def start_instance(self, instance_id: str) -> None:
        self._write("POST", f"/pods/{instance_id}/action", {"action": "start"})

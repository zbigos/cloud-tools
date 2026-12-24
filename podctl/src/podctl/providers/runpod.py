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
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from ..credentials import CredentialResolver, Scope
from ..http import HTTPClient
from ..models import Balance, Instance, InstanceSpec, Kind, Shape, Status
from . import register
from .base import NotFound, OutcomeUnknown, Provider, ProviderError, unique_name
from .runpod_pods import create_body, to_instance
from .runpod_shapes import cpu_shapes, gpu_shapes, to_decimal

log = logging.getLogger(__name__)

API_BASE = "https://api.runpod.io/v2"


@register
class RunPodProvider(Provider):
    """Settings: ``cloud`` (SECURE or COMMUNITY), ``default_image``, ``api_base``."""

    name = "runpod"
    default_image = "python:3.12-slim"

    def __init__(self, resolver: CredentialResolver, settings: dict[str, Any] | None = None,
                 http: HTTPClient | None = None) -> None:
        super().__init__(resolver, settings)
        self.http = http or HTTPClient(self.settings.get("api_base", API_BASE))
        self.cloud = self.settings.get("cloud", "SECURE")
        self.default_image = self.settings.get("default_image", self.default_image)
        self._shape_cache: list[Shape] | None = None

    # -- plumbing -----------------------------------------------------------
    def _get(self, path: str, **params: str | None) -> Any:
        """GET with the read key. Parameters that are None are left out."""
        return self.http.request("GET", path, secret=self.credential(Scope.READ),
                                 params={k: v for k, v in params.items() if v is not None} or None)

    def _write(self, method: str, path: str, json: Any = None) -> Any:
        """A changing request, with the write key."""
        return self.http.request(method, path, secret=self.credential(Scope.WRITE), json=json)

    # -- shapes -------------------------------------------------------------
    def list_shapes(self, kind: Kind | None = None) -> list[Shape]:
        """The catalog, fetched once per provider object. A GPU is listed as one card; see ``find_shape``."""
        if self._shape_cache is None:
            cpus = self._get("/catalog/cpus", include="AVAILABILITY", product="POD")
            gpus = self._get("/catalog/gpus", include="AVAILABILITY", product="POD")
            self._shape_cache = cpu_shapes(cpus) + gpu_shapes(gpus, self.cloud)
        return [s for s in self._shape_cache if kind is None or s.kind is kind]

    def find_shape(self, shape_id: str) -> Shape | None:
        """Also understands a GPU count (``gpu:<id>:4``) and multiplies the price by it."""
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
    def list_instances(self) -> list[Instance]:
        """Follows the pagination to the end."""
        out, cursor = [], None
        while True:
            data = self._get("/pods", cursor=cursor)
            out += [to_instance(p) for p in data.get("pods", [])]
            pg = data.get("pagination") or {}
            if not pg.get("hasNextPage") or not pg.get("nextCursor"):
                return out
            cursor = pg["nextCursor"]

    def get_instance(self, instance_id: str) -> Instance:
        """Raises NotFound for an unknown id."""
        return to_instance(self._get(f"/pods/{instance_id}"))

    def balance(self) -> Balance:
        """The hourly cost counts running and starting pods. It is 0 if they cannot be listed."""
        b = self._get("/billing/balance")
        try:
            spend = sum((i.cost_per_hr or Decimal(0) for i in self.list_instances()
                         if i.status in (Status.RUNNING, Status.PENDING)), Decimal(0))
        except ProviderError as e:  # key may have billing:read but not pods:read
            log.info("couldn't list pods for burn rate: %s", e)
            spend = Decimal(0)
        return Balance(self.name, to_decimal(b.get("balanceAmount")) or Decimal(0), spend_per_hr=spend)

    # -- create / destroy ---------------------------------------------------
    def build_create_body(self, spec: InstanceSpec) -> dict[str, Any]:
        """Pure function of the spec (no network), so it's unit-testable."""
        return create_body(spec, cloud=self.cloud, shapes=self._shape_cache or [])

    # -- volumes (network = per data center, global = usage-billed, any DC) ---
    def _paged(self, path: str, key: str) -> list[dict[str, Any]]:
        """All entries under ``key`` from every page of ``path``."""
        out, cursor = [], None
        while True:
            data = self._get(path, cursor=cursor)
            out += data.get(key, [])
            pg = data.get("pagination") or {}
            if not pg.get("hasNextPage") or not pg.get("nextCursor"):
                return out
            cursor = pg["nextCursor"]

    def list_volumes(self) -> list[dict[str, Any]]:
        """All network + global volumes, each tagged with ``kind``."""
        out = [{**v, "kind": "network"} for v in self._paged("/network-volumes", "networkVolumes")]
        try:
            out += [{**v, "kind": "global"} for v in self._paged("/global-volumes", "globalVolumes")]
        except ProviderError as e:
            log.info("couldn't list global volumes: %s", e)
        return out

    def resolve_volume(self, ref: str) -> dict[str, Any]:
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
        """Create a pod, once. If the answer is lost, look for a pod with its name and return that;
        raise OutcomeUnknown if there isn't exactly one. Fills in the name and the volume
        ids of ``spec``, and its region if a network volume dictates it."""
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
        return to_instance(res)

    def destroy_instance(self, instance_id: str) -> None:
        """Also succeeds if the pod is already gone."""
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
        return to_instance(self._write("PATCH", f"/pods/{instance_id}", {"stopAt": val}))

    def stop_instance(self, instance_id: str) -> None:
        """Wipes everything outside the mounted volumes."""
        self._write("POST", f"/pods/{instance_id}/action", {"action": "stop"})

    def start_instance(self, instance_id: str) -> None:
        """Start a stopped pod again."""
        self._write("POST", f"/pods/{instance_id}/action", {"action": "start"})

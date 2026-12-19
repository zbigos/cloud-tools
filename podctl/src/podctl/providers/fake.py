"""In-memory provider for tests and dry runs. Optionally persists to a JSON file
(``[providers.fake] state_file = "..."``) so the CLI can be exercised offline."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from ..credentials import Scope
from ..models import Balance, Instance, InstanceSpec, Kind, Shape, SSHInfo, Status
from . import register
from .base import NotFound, Provider, ProviderError

SHAPES = [
    Shape("fake", "cpu-2-4", Kind.CPU, "2 vCPU / 4 GB", vcpus=2, memory_gb=4, price_per_hr=Decimal("0.06"), available=True),
    Shape("fake", "cpu-8-16", Kind.CPU, "8 vCPU / 16 GB", vcpus=8, memory_gb=16, price_per_hr=Decimal("0.24"), available=True),
    Shape("fake", "gpu-a100", Kind.GPU, "A100 80GB", vcpus=16, memory_gb=125, gpu_type="A100", gpu_count=1,
          gpu_memory_gb=80, price_per_hr=Decimal("1.64"), spot_price_per_hr=Decimal("0.89"), available=False),
]


@register
class FakeProvider(Provider):
    name = "fake"

    def __init__(self, resolver, settings=None):
        super().__init__(resolver, settings)
        self._state_file = Path(self.settings["state_file"]).expanduser() if self.settings.get("state_file") else None
        self._instances: dict[str, Instance] = {}
        self._balance = Decimal(str(self.settings.get("balance", "25.00")))
        self._load()

    def _load(self):
        if self._state_file and self._state_file.exists():
            for d in json.loads(self._state_file.read_text()):
                d["status"] = Status(d["status"])
                d["cost_per_hr"] = Decimal(str(d["cost_per_hr"]))
                d["created_at"] = datetime.fromisoformat(d["created_at"])
                d["stop_at"] = datetime.fromisoformat(d["stop_at"]) if d.get("stop_at") else None
                d["ssh"] = SSHInfo(**d["ssh"]) if d.get("ssh") else None
                self._instances[d["id"]] = Instance(**d)

    def _save(self):
        if self._state_file:
            from ..models import to_jsonable
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            self._state_file.write_text(json.dumps([to_jsonable(i) for i in self._instances.values()]))

    def list_shapes(self, kind=None):
        self.credential(Scope.READ)
        return [s for s in SHAPES if kind is None or s.kind is kind]

    def list_instances(self):
        self.credential(Scope.READ)
        return list(self._instances.values())

    def get_instance(self, instance_id):
        self.credential(Scope.READ)
        try:
            return self._instances[instance_id]
        except KeyError:
            raise NotFound(f"no instance {instance_id}") from None

    def balance(self):
        self.credential(Scope.READ)
        spend = sum((i.cost_per_hr or 0 for i in self._instances.values() if i.status is Status.RUNNING), Decimal(0))
        return Balance("fake", self._balance, spend_per_hr=spend)

    def create_instance(self, spec: InstanceSpec):
        self.credential(Scope.WRITE)
        shape = next((s for s in SHAPES if s.id == spec.shape), None)
        if shape is None:
            raise ProviderError(f"unknown shape {spec.shape}")
        if shape.available is False:
            raise ProviderError(f"no capacity for {spec.shape}")
        iid = uuid.uuid4().hex[:12]
        inst = Instance(
            provider="fake", id=iid, name=spec.name or f"podctl-{iid[:6]}", status=Status.RUNNING,
            raw_status="RUNNING", shape=shape.id, image=spec.image, vcpus=shape.vcpus,
            memory_gb=shape.memory_gb, cost_per_hr=shape.spot_price_per_hr if spec.spot else shape.price_per_hr,
            created_at=datetime.now(timezone.utc),
            stop_at=(datetime.now(timezone.utc) + timedelta(seconds=spec.max_runtime_s)) if spec.max_runtime_s else None,
            # point at a real sshd (e.g. localhost) to exercise the workload runner offline
            ssh=SSHInfo(self.settings["ssh_host"], int(self.settings.get("ssh_port", 22)),
                        self.settings.get("ssh_user", "root")) if self.settings.get("ssh_host") else None,
        )
        self._instances[iid] = inst
        self._save()
        return inst

    def set_auto_stop(self, instance_id, at):
        from dataclasses import replace
        self.credential(Scope.WRITE)
        inst = replace(self.get_instance(instance_id), stop_at=at)
        self._instances[instance_id] = inst
        self._save()
        return inst

    def destroy_instance(self, instance_id):
        self.credential(Scope.WRITE)
        if self._instances.pop(instance_id, None) is None:
            raise NotFound(f"no instance {instance_id}")
        self._save()

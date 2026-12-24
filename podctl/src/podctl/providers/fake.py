"""In-memory provider for tests and dry runs. Optionally persists to a JSON file
(``[providers.fake] state_file = "..."``) so the CLI can be exercised offline, by several
processes at once if need be."""

from __future__ import annotations

import fcntl
import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..credentials import CredentialResolver, Scope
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
    """Instances that exist only here, or in ``state_file``. Settings: ``state_file``, ``balance``, and
    ``ssh_host``, ``ssh_port`` and ``ssh_user`` for the endpoint every instance claims to have."""

    name = "fake"

    def __init__(self, resolver: CredentialResolver, settings: dict[str, Any] | None = None) -> None:
        super().__init__(resolver, settings)
        self._state_file = Path(self.settings["state_file"]).expanduser() if self.settings.get("state_file") else None
        self._instances: dict[str, Instance] = {}
        self._balance = Decimal(str(self.settings.get("balance", "25.00")))
        self._load()

    @contextmanager
    def _changing(self) -> Iterator[None]:
        """Reload, let the caller change the instances, save; one process at a time."""
        if self._state_file is None:
            yield
            return
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        with self._state_file.with_suffix(".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._load()
            yield
            self._save()

    def _load(self) -> None:
        """Read ``state_file``, if there is one, dropping what is in memory."""
        if self._state_file and self._state_file.exists():
            self._instances = {}
            for d in json.loads(self._state_file.read_text()):
                d["status"] = Status(d["status"])
                d["cost_per_hr"] = Decimal(str(d["cost_per_hr"]))
                d["created_at"] = datetime.fromisoformat(d["created_at"])
                d["stop_at"] = datetime.fromisoformat(d["stop_at"]) if d.get("stop_at") else None
                d["ssh"] = SSHInfo(**d["ssh"]) if d.get("ssh") else None
                self._instances[d["id"]] = Instance(**d)

    def _save(self) -> None:
        """Replace ``state_file`` in one step."""
        if self._state_file:
            from ..models import to_jsonable
            new = self._state_file.with_suffix(".new")
            new.write_text(json.dumps([to_jsonable(i) for i in self._instances.values()]))
            new.replace(self._state_file)

    def list_shapes(self, kind: Kind | None = None) -> list[Shape]:
        """The three shapes in ``SHAPES``."""
        self.credential(Scope.READ)
        return [s for s in SHAPES if kind is None or s.kind is kind]

    def list_instances(self) -> list[Instance]:
        """Rereads ``state_file``, so changes by other processes show up."""
        self.credential(Scope.READ)
        self._load()
        return list(self._instances.values())

    def get_instance(self, instance_id: str) -> Instance:
        """Rereads ``state_file`` first. Raises NotFound for an unknown id."""
        self.credential(Scope.READ)
        self._load()
        try:
            return self._instances[instance_id]
        except KeyError:
            raise NotFound(f"no instance {instance_id}") from None

    def balance(self) -> Balance:
        """The ``balance`` setting (default 25), which never goes down."""
        self.credential(Scope.READ)
        spend = sum((i.cost_per_hr or Decimal(0) for i in self._instances.values()
                     if i.status is Status.RUNNING), Decimal(0))
        return Balance("fake", self._balance, spend_per_hr=spend)

    def create_instance(self, spec: InstanceSpec) -> Instance:
        """RUNNING at once. Raises ProviderError for an unknown shape and for ``gpu-a100``, which is
        always sold out."""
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
        with self._changing():
            self._instances[iid] = inst
        return inst

    def set_auto_stop(self, instance_id: str, at: datetime | None) -> Instance:
        """Only records the time: nothing here ever stops an instance."""
        self.credential(Scope.WRITE)
        with self._changing():
            if instance_id not in self._instances:
                raise NotFound(f"no instance {instance_id}")
            inst = self._instances[instance_id] = replace(self._instances[instance_id], stop_at=at)
        return inst

    def destroy_instance(self, instance_id: str) -> None:
        """Raises NotFound for an unknown id."""
        self.credential(Scope.WRITE)
        with self._changing():
            if self._instances.pop(instance_id, None) is None:
                raise NotFound(f"no instance {instance_id}")

"""Provider-neutral data model.

Every provider maps its own API objects onto these. Anything provider-specific
that doesn't fit goes into ``extra`` (never silently dropped).
"""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any


class Kind(str, enum.Enum):
    CPU = "cpu"
    GPU = "gpu"


class Status(str, enum.Enum):
    PENDING = "pending"        # requested, not yet running
    RUNNING = "running"
    STOPPED = "stopped"        # exists, not billed for compute (may bill for disk)
    TERMINATED = "terminated"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Shape:
    """A rentable machine configuration ("capacity shape")."""

    provider: str
    id: str                    # what you pass to InstanceSpec.shape
    kind: Kind
    name: str
    vcpus: int | None = None
    memory_gb: float | None = None
    gpu_type: str | None = None
    gpu_count: int = 0
    gpu_memory_gb: float | None = None
    price_per_hr: Decimal | None = None          # on-demand, USD
    spot_price_per_hr: Decimal | None = None     # interruptible, USD
    available: bool | None = None                # None = provider didn't say
    extra: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class SSHInfo:
    host: str
    port: int
    user: str = "root"


@dataclass(frozen=True)
class Instance:
    provider: str
    id: str
    name: str
    status: Status
    raw_status: str | None = None
    shape: str | None = None
    image: str | None = None
    vcpus: int | None = None
    memory_gb: float | None = None
    gpu_count: int = 0
    cost_per_hr: Decimal | None = None
    created_at: datetime | None = None
    stop_at: datetime | None = None   # provider-side auto-stop, if set
    ssh: SSHInfo | None = None
    extra: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class Balance:
    provider: str
    balance: Decimal
    spend_per_hr: Decimal = Decimal(0)
    spend_limit: Decimal | None = None
    currency: str = "USD"

    @property
    def hours_remaining(self) -> float | None:
        if self.spend_per_hr <= 0:
            return None
        return float(self.balance / self.spend_per_hr)


@dataclass
class InstanceSpec:
    """What to create. Provider-neutral; use ``provider_options`` for the rest."""

    shape: str
    image: str
    name: str | None = None
    disk_gb: int = 10
    env: dict[str, str] = field(default_factory=dict)
    ports: list[str] = field(default_factory=lambda: ["22/tcp"])
    start_cmd: list[str] | None = None
    ssh_public_key: str | None = None
    spot: bool = False
    region: str | None = None
    # Dead-man's switch: provider-side auto-stop after this many seconds, so a
    # crashed client can't leave a pod burning money forever. None = no limit.
    max_runtime_s: int | None = None
    # Existing persistent volumes to attach: (volume id, mount path)
    volumes: list[tuple[str, str]] = field(default_factory=list)
    provider_options: dict[str, Any] = field(default_factory=dict)


def to_jsonable(obj: Any) -> Any:
    """Dataclass/enum/Decimal/datetime -> plain JSON types (for --json output)."""
    if hasattr(obj, "__dataclass_fields__"):
        obj = asdict(obj)
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj

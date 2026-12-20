"""Read-only discovery of pods already running via podctl.

The orchestrator stays standalone, so this shells out to ``podctl --json ls``
and reads podctl's serve-state file (``~/.cache/podctl/serve.json``, which
records which preset each instance serves). Nothing here creates, stops, or
destroys anything: external pods are *observed*, never managed. If podctl
is missing or its API is unreachable, discovery returns ``[]`` and the
daemon carries on.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

Runner = Callable[..., "subprocess.CompletedProcess[str]"]

DEFAULT_SERVE_STATE = Path("~/.cache/podctl/serve.json").expanduser()


@dataclass(frozen=True)
class ExternalPod:
    instance_id: str
    name: str
    status: str
    shape: str
    model: str | None          # preset key from serve state, if podctl launched it
    cost_per_hr: float | None  # provider-reported, not an estimate
    provider: str
    created_at: datetime | None = None
    stop_at: datetime | None = None

    def to_dict(self) -> dict:
        return {
            "instance_id": self.instance_id, "name": self.name, "status": self.status,
            "shape": self.shape, "model": self.model, "cost_per_hr": self.cost_per_hr,
            "provider": self.provider,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "stop_at": self.stop_at.isoformat() if self.stop_at else None,
        }


def _parse_dt(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def parse_ls(payload: dict, serve_state: dict | None) -> list[ExternalPod]:
    """Turn ``podctl --json ls`` output into external pods."""
    serve_state = serve_state or {}
    pods = []
    for inst in payload.get("instances", []):
        if inst.get("status") == "terminated":
            continue
        pods.append(ExternalPod(
            instance_id=str(inst.get("id", "")),
            name=str(inst.get("name") or inst.get("id", "")),
            status=str(inst.get("status", "")),
            shape=str(inst.get("shape", "")),
            model=(serve_state.get(str(inst.get("id", "")), {}) or {}).get("model"),
            cost_per_hr=float(inst["cost_per_hr"]) if inst.get("cost_per_hr") is not None else None,
            provider=str(inst.get("provider", "")),
            created_at=_parse_dt(inst.get("created_at")),
            stop_at=_parse_dt(inst.get("stop_at")),
        ))
    return pods


def discover_pods(*, podctl_bin: str = "podctl", serve_state_path: Path | None = None,
                  runner: Runner = subprocess.run) -> list[ExternalPod]:
    """Run ``podctl --json ls`` and parse it; ``[]`` on any failure."""
    try:
        proc = runner([podctl_bin, "--json", "ls"], capture_output=True, text=True, timeout=15)
        if proc.returncode != 0:
            return []
        payload = json.loads(proc.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return []
    state: dict = {}
    try:
        raw = json.loads((serve_state_path or DEFAULT_SERVE_STATE).read_text())
        if isinstance(raw, dict):
            state = raw
    except (OSError, ValueError):
        pass
    return parse_ls(payload, state)

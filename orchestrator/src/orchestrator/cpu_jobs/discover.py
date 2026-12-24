"""Read-only discovery of pods already running via podctl.

The orchestrator stays standalone, so this shells out to ``podctl --json ls``
and reads podctl's serve-state file (``~/.cache/podctl/serve.json``, which
records which preset each instance serves). Nothing here creates, stops, or
destroys anything: external pods are *observed*, never managed. If podctl
is missing or its API is unreachable, discovery raises :class:`DiscoveryError`:
"couldn't look" must never read as "nothing is running".
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

Runner = Callable[..., "subprocess.CompletedProcess[str]"]

DEFAULT_SERVE_STATE = Path("~/.cache/podctl/serve.json").expanduser()


class DiscoveryError(RuntimeError):
    """``podctl ls`` failed, so we don't know what is running."""


@dataclass(frozen=True)
class ExternalPod:
    """One pod as ``podctl ls`` lists it, whoever started it."""

    instance_id: str
    name: str
    status: str
    shape: str
    model: str | None          # preset key from serve state, if podctl launched it
    cost_per_hr: float | None  # provider-reported, not an estimate
    provider: str
    created_at: datetime | None = None
    stop_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        """The fields as JSON types."""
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


def parse_ls(payload: dict[str, Any], serve_state: dict[str, Any] | None) -> list[ExternalPod]:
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
    """Run ``podctl --json ls`` and parse it. Raises :class:`DiscoveryError` if that fails."""
    try:
        proc = runner([podctl_bin, "--json", "ls"], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise DiscoveryError("podctl ls timed out") from None
    except OSError as e:
        raise DiscoveryError(f"can't run podctl: {e}") from None
    if proc.returncode != 0:
        raise DiscoveryError(f"podctl ls failed: {(proc.stderr or '').strip()[-300:] or proc.returncode}")
    try:
        payload = json.loads(proc.stdout)
    except ValueError:
        raise DiscoveryError("podctl ls did not answer with JSON") from None
    state: dict[str, Any] = {}
    try:
        raw = json.loads((serve_state_path or DEFAULT_SERVE_STATE).read_text())
        if isinstance(raw, dict):
            state = raw
    except (OSError, ValueError):
        pass
    return parse_ls(payload, state)

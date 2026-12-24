"""One-shot ``podctl`` commands and their JSON answers.

Everything that touches money goes through here, so it can be counted, faked and timed
out in one place. A failure is a :class:`PodctlError`; it never means "nothing there".
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from .discover import DiscoveryError, ExternalPod, discover_pods
from ..store import JobError

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class PodctlError(JobError):
    """podctl failed, timed out, or said something unexpected."""


class PodctlClient:
    """Runs ``podctl`` and waits for it. ``runner`` replaces ``subprocess.run`` in tests."""

    def __init__(self, podctl_bin: str = "podctl", *, runner: Runner = subprocess.run) -> None:
        self.podctl_bin = podctl_bin
        self._runner = runner

    def _run(self, *args: str, timeout: float = 90) -> str:
        try:
            proc = self._runner([self.podctl_bin, *args], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise PodctlError(f"podctl {args[0]} did not answer within {timeout:g}s") from None
        except OSError as e:
            raise PodctlError(f"can't run {self.podctl_bin}: {e}") from None
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise PodctlError(f"podctl {' '.join(args)} failed ({proc.returncode}): {detail}")
        return proc.stdout

    def _json(self, *args: str) -> dict[str, Any]:
        out = self._run("--json", *args)
        try:
            answer = json.loads(out)
        except ValueError:
            answer = None
        if not isinstance(answer, dict):
            raise PodctlError(f"podctl {args[0]} did not answer with JSON: {out[:200]!r}")
        return answer

    def price(self, shape: str, *, spot: bool = False) -> float | None:
        """$/hr, or None if the provider doesn't say."""
        value = self._json("price", shape).get("spot_price_per_hr" if spot else "price_per_hr")
        return None if value is None else float(value)

    def set_deadline(self, instance_id: str, at: datetime) -> datetime:
        """Move the provider-side auto-stop. Returns the time the provider now holds."""
        wanted = at.astimezone(timezone.utc).replace(microsecond=0)
        answer = self._json("extend", instance_id, "--until", wanted.isoformat(), "-y")
        try:
            held = datetime.fromisoformat(answer["stop_at"])
        except (KeyError, TypeError, ValueError):
            raise PodctlError(f"podctl extend {instance_id}: no stop_at in the answer") from None
        if held > wanted.replace(microsecond=999_999):
            raise PodctlError(f"asked for {instance_id} to stop at {wanted}, but the provider says {held}")
        return held

    def destroy(self, instance_id: str) -> None:
        """Destroy a pod. Returning means that podctl confirmed it."""
        self._run("destroy", instance_id, "-y", timeout=150)

    def list_pods(self) -> list[ExternalPod]:
        """All pods that aren't terminated, also those the daemon didn't start."""
        try:
            return discover_pods(podctl_bin=self.podctl_bin, runner=self._runner)
        except DiscoveryError as e:
            raise PodctlError(str(e)) from None

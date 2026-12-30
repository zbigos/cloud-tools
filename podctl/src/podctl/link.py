"""An SSH connection that may drop, to a pod that may be gone: when to try again, when to stop.

Only ``podctl run`` uses this. ``podctl exec`` and ``podctl ssh`` end with their connection.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import IO, TypeVar

from .credentials import CredentialError
from .models import Instance, Status
from .providers.base import NotFound, Provider, ProviderError
from .ssh import SSHTarget

T = TypeVar("T")

ALIVE_S = 15  # a silent connection counts as dropped after three times this
FIRST_DELAY_S, MAX_DELAY_S = 1.0, 30.0  # between attempts, doubling
STEADY_S = 60.0  # a connection that held this long starts the delays over
NO_STOP_LIMIT_S = 30 * 60.0  # how long to try without any contact if the pod has no auto-stop
STOP_GRACE = timedelta(minutes=10)  # the auto-stop may have been moved while we can't ask

_NEW_HOST_KEY = "Host key verification failed"


class Dropped(Exception):
    """The SSH connection failed. Says nothing about what was running over it."""


class PodLost(ProviderError):
    """There is no point in connecting again."""


def last_line(text: str) -> str:
    """The end of what ssh or tar had to say, for an error message."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:300] if lines else ""


def check(rc: int, errors: str) -> None:
    """Raise :class:`Dropped` if this exit code of ssh is its own: 255, or killed by a signal."""
    if rc == 255 or rc < 0:
        raise Dropped(last_line(errors) or f"ssh ended with {rc}")


def read_back(file: IO[bytes]) -> str:
    """What a process wrote to a temporary file that it got as its stderr."""
    file.seek(0)
    return file.read().decode(errors="replace")


class Link:
    """The way to one pod. :meth:`keep_trying` repeats a step until its connection holds."""

    def __init__(self, provider: Provider, inst: Instance, key_path: str | Path, say: Callable[[str], None]) -> None:
        self._provider = provider
        self._inst = inst
        self._key_path = key_path
        self.say = say
        self._lost_at: float | None = None

    def ssh(self, line: str) -> list[str]:
        """The ssh command for a remote shell line. Ask again for each attempt: a pod can move."""
        target = SSHTarget.from_instance(self._inst, self._key_path)
        return [*target.base_args(alive_s=ALIVE_S), line]

    def call(self, line: str) -> None:
        """Run a short remote line whose output doesn't matter. Raises :class:`Dropped`, or
        ProviderError if the line itself fails."""
        r = subprocess.run(self.ssh(line), stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
        check(r.returncode, r.stderr)
        if r.returncode != 0:
            raise ProviderError(f"preparing the pod failed: {last_line(r.stderr) or r.returncode}")

    def up(self) -> None:
        """A step got through. Tells the user, if the connection was lost before."""
        if self._lost_at is not None:
            self.say(f"  reconnected after {time.monotonic() - self._lost_at:.0f}s")
            self._lost_at = None

    def keep_trying(self, step: Callable[[], T]) -> T:
        """Run ``step`` until it doesn't raise :class:`Dropped`, so it must be safe to repeat.

        Raises :class:`PodLost` once the pod is gone or its auto-stop has passed.
        """
        delay = FIRST_DELAY_S
        while True:
            began = time.monotonic()
            try:
                result = step()
            except Dropped as e:
                if self._lost_at is None:
                    self._lost_at = time.monotonic()
                    self.say(f"  connection to the pod lost ({e}), reconnecting")
                self._check_pod(str(e), self._lost_at)
                if time.monotonic() - began > STEADY_S:
                    delay = FIRST_DELAY_S
                time.sleep(delay)
                delay = min(2 * delay, MAX_DELAY_S)
            else:
                self.up()
                return result

    def _check_pod(self, reason: str, lost_at: float) -> None:
        """Raise :class:`PodLost` if another attempt is pointless. One call to the provider."""
        pod = self._inst
        asked = True
        try:
            pod = self._provider.get_instance(pod.id)
        except NotFound:
            raise PodLost(f"pod {pod.id} is gone") from None
        except (ProviderError, CredentialError, OSError):
            asked = False  # their API can be down as well; go by what we know
        if pod.status in (Status.STOPPED, Status.TERMINATED):
            raise PodLost(f"pod {pod.id} was stopped (status {pod.raw_status or pod.status.value})")
        if _NEW_HOST_KEY in reason:
            raise PodLost(f"pod {pod.id} answers with a new SSH host key, so it was restarted and the command is gone")
        # Its address or auto-stop may have changed. An answer without them changes nothing.
        self._inst = replace(pod, ssh=pod.ssh or self._inst.ssh, stop_at=pod.stop_at or self._inst.stop_at)
        if stop_at := self._inst.stop_at:
            if datetime.now(timezone.utc) >= stop_at + (timedelta(0) if asked else STOP_GRACE):
                raise PodLost(f"can't reach pod {pod.id}, and its auto-stop has passed ({stop_at:%Y-%m-%d %H:%M} UTC)")
        elif time.monotonic() - lost_at > NO_STOP_LIMIT_S:
            raise PodLost(f"can't reach pod {pod.id} for {NO_STOP_LIMIT_S / 60:.0f} minutes, and it has no auto-stop")

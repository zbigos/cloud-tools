"""What ``podctl ls`` says, asked as rarely as possible.

A failed ``ls`` is never shown or treated as "no pods": the last known list is kept for
display, with the error next to it, and :meth:`PodListing.this_tick` raises.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from .discover import ExternalPod
from .podctl_client import PodctlClient, PodctlError


class PodListing:
    """The one place that asks for the list of pods, for display as well as for decisions."""

    def __init__(self, client: PodctlClient, discover: Callable[[], list[ExternalPod]] | None, ttl: float) -> None:
        self._client = client
        self._discover = discover  # None: the same podctl as everything else
        self._ttl = ttl
        self._lock = threading.Lock()
        self._read_at: float | None = None
        self._pods: list[ExternalPod] = []
        self._tick: list[ExternalPod] | PodctlError | None = None
        self.error: str | None = None  # why the last attempt failed

    def cached(self) -> list[ExternalPod]:
        """For display and adoption: at most ``ttl`` seconds old, or the last list that worked."""
        with self._lock:
            if self._read_at is None or time.monotonic() - self._read_at >= self._ttl:
                self._store(self._read(self._discover or self._client.list_pods))
            return list(self._pods)

    def begin_tick(self) -> None:
        """Forget the answer of the previous tick, so that :meth:`this_tick` asks again."""
        self._tick = None

    def this_tick(self) -> list[ExternalPod]:
        """For decisions about money: read during this tick, once at most. Raises if it failed."""
        if self._tick is None:
            with self._lock:
                self._tick = self._read(self._client.list_pods)
                if self._discover is None:
                    self._store(self._tick)
        if isinstance(self._tick, PodctlError):
            raise self._tick
        return self._tick

    def forget(self, instance_id: str) -> None:
        """We just destroyed it: don't offer it again from the cache."""
        with self._lock:
            self._pods = [p for p in self._pods if p.instance_id != instance_id]

    @staticmethod
    def _read(source: Callable[[], list[ExternalPod]]) -> list[ExternalPod] | PodctlError:
        try:
            return source()
        except Exception as e:
            return e if isinstance(e, PodctlError) else PodctlError(str(e))

    def _store(self, answer: list[ExternalPod] | PodctlError) -> None:
        self._read_at = time.monotonic()
        if isinstance(answer, PodctlError):
            self.error = str(answer)
        else:
            self._pods, self.error = answer, None

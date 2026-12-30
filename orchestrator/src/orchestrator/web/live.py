"""The event stream that tells an open page to fetch itself again."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

from ..store import JobStore

POLL_S = 0.5  # also the shortest time between two events, however much is written
QUIET_S = 10.0  # ages and "not responding" change without any write

RETRY = b"retry: 1000\n\n"  # how long a browser waits before it connects again, in ms
CHANGE = b"data: change\n\n"


def change_events(store: JobStore, stop: threading.Event, *,
                  poll_s: float = POLL_S, quiet_s: float = QUIET_S) -> Iterator[bytes]:
    """Server-sent events: one at once, one after each change of the database, and one every
    ``quiet_s`` seconds without any. Ends when ``stop`` is set.

    An event says only that something changed. Commits of other processes count too, such as
    ``cloudctl``.
    """
    yield RETRY
    with store.commit_counter() as commits:
        while not stop.is_set():
            seen, sent_at = commits(), time.monotonic()
            yield CHANGE
            while not stop.wait(poll_s) and commits() == seen and time.monotonic() - sent_at < quiet_s:
                pass

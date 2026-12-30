"""``podctl run --events PATH``: what happened, as one JSON object per line.

This is the contract with programs that drive podctl. The file is opened by podctl
alone and is never passed to ssh, so nothing the remote command prints can end up in it.

Every line has ``event`` and ``ts`` (UTC ISO). ``finished`` is always the last one; a
file without it means podctl was killed. ``error.kind`` says whether a retry makes sense:
``capacity`` and ``provider`` are worth retrying, ``other`` isn't.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import to_jsonable
from .providers.base import OutcomeUnknown, ProviderError

_LIMIT = "_concurrency_exceeded"  # RunPod's 409: CPU_CONCURRENCY_EXCEEDED, GPU_CONCURRENCY_EXCEEDED
_CAPACITY = ("no longer any instances available", "no capacity", "out of capacity", "not enough capacity")


def error_kind(exc: BaseException) -> str:
    """``capacity`` | ``limit`` (the account's) | ``provider`` (rate limit, 5xx, network) | ``other``."""
    if not isinstance(exc, ProviderError):
        return "other"
    if exc.status == 409 and _LIMIT in f"{exc} {exc.body}".lower():
        return "limit"
    if any(marker in str(exc).lower() for marker in _CAPACITY):
        return "capacity"
    status = exc.status or 0
    return "provider" if isinstance(exc, OutcomeUnknown) or status == 429 or status >= 500 else "other"


class EventLog:
    """Appends events to ``path``; does nothing without one."""

    def __init__(self, path: Path | None = None) -> None:
        self._fd: int | None = None
        if path is not None:
            # os.open'd descriptors are close-on-exec: ssh and tar never see this one.
            self._fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)

    def emit(self, event: str, *, must: bool = False, **fields: Any) -> None:
        """Write one line. A full disk must not stop a cleanup, so only ``must`` raises."""
        if self._fd is None:
            return
        line = json.dumps({"event": event, "ts": datetime.now(timezone.utc).isoformat(), **to_jsonable(fields)})
        try:
            os.write(self._fd, line.encode() + b"\n")
        except OSError as e:
            if must:
                raise
            print(f"!! could not record event {event!r}: {e}", file=sys.stderr)


def record(path: Path | None, body: Callable[[EventLog], int]) -> int:
    """Run ``body``, making sure the log ends with ``finished`` whatever happens."""
    log = EventLog(path)
    try:
        log.emit("started", pid=os.getpid(), must=True)
        rc = body(log)
    except BaseException as e:
        message = str(getattr(e, "message", "") or e)  # click keeps the text in .message
        if isinstance(e, KeyboardInterrupt):
            message = "interrupted"
        log.emit("error", kind=error_kind(e), message=(message or type(e).__name__)[:2000])
        log.emit("finished", rc=getattr(e, "exit_code", 1 if isinstance(e, KeyboardInterrupt) else 2))
        raise
    log.emit("finished", rc=rc)
    return rc

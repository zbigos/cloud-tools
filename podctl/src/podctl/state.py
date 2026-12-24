"""What ``model up`` knows about each pod, kept in ``~/.cache/podctl/serve.json``.

It holds the API keys of ``--public`` pods, which exist nowhere else on this
machine. So the file is 0600, writers take a lock, every write replaces the
file in one step, and a file that can't be parsed is set aside, not dropped.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

STATE_FILE = Path("~/.cache/podctl/serve.json").expanduser()


@contextmanager
def _locked() -> Iterator[None]:
    """One writer at a time, across processes and threads. The lock is a separate
    file because STATE_FILE itself is replaced on every write."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(STATE_FILE.with_name(STATE_FILE.name + ".lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # releases the lock


def _read() -> dict[str, dict[str, Any]]:
    """The saved entries. Raises ValueError if the file is damaged."""
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(state, dict):
        raise ValueError(f"expected a JSON object, found {type(state).__name__}")
    return state


def _write(state: dict[str, dict[str, Any]]) -> None:
    """Replace the file in one step. If it fails, the old file stays."""
    fd, tmp = tempfile.mkstemp(dir=STATE_FILE.parent, prefix=STATE_FILE.name + ".")  # mkstemp makes it 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, STATE_FILE)
    except BaseException:
        os.unlink(tmp)
        raise


def _set_aside(error: ValueError) -> None:
    """Rename a damaged file, since it may hold keys that exist nowhere else."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%f")
    backup = STATE_FILE.with_name(f"{STATE_FILE.name}.bad-{stamp}")
    os.replace(STATE_FILE, backup)
    os.chmod(backup, 0o600)
    log.warning("%s was unreadable (%s); kept it as %s, it may hold API keys", STATE_FILE, error, backup)


def remember(instance_id: str, **info: object) -> None:
    """Save (or replace) what we know about a pod."""
    with _locked():
        try:
            state = _read()
        except ValueError as e:
            _set_aside(e)
            state = {}
        state[instance_id] = info
        _write(state)


def recall(instance_id: str) -> dict[str, Any]:
    """What we know about a pod; empty if it was started elsewhere."""
    try:
        return _read().get(instance_id) or {}
    except ValueError as e:
        log.warning("cannot read %s: %s", STATE_FILE, e)
        return {}


def forget(instance_id: str) -> None:
    """Drop a destroyed pod's entry. Leaves a damaged file alone."""
    if not STATE_FILE.exists():
        return
    with _locked():
        try:
            state = _read()
        except ValueError as e:
            log.warning("cannot read %s: %s", STATE_FILE, e)
            return
        if state.pop(instance_id, None) is not None:
            _write(state)

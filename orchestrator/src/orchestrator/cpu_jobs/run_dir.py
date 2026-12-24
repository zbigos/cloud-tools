"""One CPU job's run directory: how the daemon follows a ``podctl run`` it doesn't own.

``podctl`` runs detached, so it survives the daemon. ``<db dir>/runs/<job id>/`` holds
everything needed to pick it up again:

- ``launch.json``: what is about to run, written before the process starts;
- ``events.jsonl``: written by podctl alone, the only source of ids, phases and results;
- ``output.log``: podctl's and the workload's text. Untrusted, read only for ``PROGRESS``;
- ``lock``: podctl inherits an flock on it, so it is locked exactly as long as podctl
  lives. Unlike a pid, that can't be confused with an unrelated process.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TypedDict

PROGRESS = re.compile(rb"^PROGRESS +(-?\d{1,9}(?:\.\d{0,9})?)\b", re.MULTILINE)
READ_LIMIT = 1 << 20


class LaunchInfo(TypedDict):
    """``launch.json``."""

    argv: list[str]
    pod_name: str
    attempt: int


class RunEvent(TypedDict, total=False):
    """One line of ``podctl run --events``; podctl's README lists which has which field."""

    event: str
    ts: str
    pid: int
    id: str | None
    name: str
    cost_per_hr: float | None
    stop_at: str | None
    rc: int
    kind: str
    message: str
    error: str


def _time(text: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(text) if text else None
    except ValueError:
        return None


@dataclass
class RunProgress:
    """What the events so far add up to."""

    pid: int | None = None
    creating_at: datetime | None = None
    created_at: datetime | None = None
    instance_id: str | None = None
    rate_per_hr: float | None = None
    stop_at: datetime | None = None
    phases: list[str] = field(default_factory=list)
    exit_rc: int | None = None
    destroyed_at: datetime | None = None
    destroy_error: str | None = None
    error_kind: str | None = None
    error: str | None = None
    finished_rc: int | None = None

    @property
    def never_created(self) -> bool:
        """podctl never asked for a pod, or made sure none came of it."""
        if self.creating_at is None:
            return True
        return self.finished_rc is not None and self.created_at is None and self.destroy_error is None

    def add(self, event: RunEvent) -> None:
        """Take in the next event. Events of an unknown kind only end up in ``phases``."""
        name, at = event.get("event", ""), _time(event.get("ts"))
        if name == "started":
            self.pid = event.get("pid")
        elif name == "creating":
            self.creating_at = at
        elif name == "created":
            self.created_at, self.instance_id = at, event.get("id")
            self.rate_per_hr, self.stop_at = event.get("cost_per_hr"), _time(event.get("stop_at"))
        elif name == "exit":
            self.exit_rc = event.get("rc")
        elif name == "destroying":  # may name a pod whose create call failed
            self.instance_id = event.get("id") or self.instance_id
        elif name == "destroyed":
            self.destroyed_at, self.destroy_error = at, None
        elif name == "destroy_failed":
            self.destroy_error = event.get("error") or "unknown error"
        elif name == "error":
            self.error_kind, self.error = event.get("kind"), event.get("message")
        elif name == "finished":
            self.finished_rc = event.get("rc", 1)
        self.phases.append(name)


class RunDir:
    """The files of one CPU job's runs. A new attempt moves the last one's to ``previous-*``."""

    def __init__(self, root: Path, job_id: str) -> None:
        self.path = root / job_id
        self._output_offset: int | None = None

    def start(self, argv: Sequence[str], *, pod_name: str, attempt: int) -> subprocess.Popen[bytes]:
        """Start podctl detached. Raises ``BlockingIOError`` if an earlier one still lives."""
        self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = os.open(self.path / "lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in ("events.jsonl", "output.log"):  # keep the previous attempt's for debugging
                if (self.path / name).exists():
                    os.replace(self.path / name, self.path / f"previous-{name}")
            self._write_launch(LaunchInfo(argv=list(argv), pod_name=pod_name, attempt=attempt))
            self._output_offset = 0
            out = os.open(self.path / "output.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                        start_new_session=True, pass_fds=(lock,))
            finally:
                os.close(out)
        finally:
            os.close(lock)  # podctl's copy keeps it locked

    def _write_launch(self, info: LaunchInfo) -> None:
        temporary = self.path / "launch.json.tmp"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # argv may hold secrets from --env
        with os.fdopen(fd, "w") as f:
            json.dump(info, f, indent=2)
        os.replace(temporary, self.path / "launch.json")

    def is_running(self) -> bool:
        """Is podctl alive? Asks for the lock, so it is right after a daemon restart too."""
        try:
            lock = os.open(self.path / "lock", os.O_RDWR)
        except FileNotFoundError:
            return False
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True
        finally:
            os.close(lock)

    def progress(self, attempt: int) -> RunProgress:
        """The events of ``attempt``; empty if it never got as far as being started."""
        result = RunProgress()
        try:
            launch: LaunchInfo = json.loads((self.path / "launch.json").read_text())
            if launch["attempt"] != attempt:
                return result
            lines = (self.path / "events.jsonl").read_bytes().split(b"\n")
        except (OSError, ValueError, KeyError):
            return result
        for line in lines[:-1]:  # whatever follows the last newline is still being written
            try:
                result.add(json.loads(line))
            except (ValueError, AttributeError):
                continue
        return result

    def percent(self) -> float | None:
        """The last ``PROGRESS n`` printed since the previous call, clamped to 0-100."""
        try:
            with (self.path / "output.log").open("rb") as f:
                size = f.seek(0, os.SEEK_END)
                start = max(0, size - READ_LIMIT, self._output_offset or 0)
                f.seek(start)
                chunk = f.read(READ_LIMIT)
        except OSError:
            return None
        complete = chunk.rfind(b"\n") + 1
        self._output_offset = start + complete
        found = PROGRESS.findall(chunk[:complete])
        return min(100.0, max(0.0, float(found[-1]))) if found else None

    def output_tail(self, limit: int = 300) -> str:
        """The last ``limit`` bytes of the output, for error messages. Empty if there is none."""
        try:
            with (self.path / "output.log").open("rb") as f:
                f.seek(max(0, f.seek(0, os.SEEK_END) - limit))
                return f.read().decode("utf-8", "replace").strip()
        except OSError:
            return ""

"""The daemon as a process: one per database, and restartable at any moment.

- SIGTERM or Ctrl-C: exit now. CPU jobs go on without us and agents stop between two
  steps; the next daemon picks both up.
- SIGHUP (``cloudctl restart``): the same, but the process then replaces itself with a
  fresh one, started with the same command, so that it runs the code now on disk. The pid
  stays the same, which keeps process managers happy.

Nothing leaks from one to the next: Python opens files and sockets close-on-exec, and
podctl is only given the lock of its own run directory.
"""

from __future__ import annotations

import fcntl
import logging
import os
import signal
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import FrameType, TracebackType

from .heartbeat import announce
from .server import OrchestratorApp
from .web.handler import WebServer

log = logging.getLogger(__name__)

LAST_TICK_S = 5.0  # how long a tick in progress may take to finish; after that it is cut off, which is safe


class AlreadyRunning(RuntimeError):
    """Another daemon works on this database."""


class InstanceLock:
    """Held while scheduling on a database: two schedulers would start jobs twice.

    The kernel drops the lock when the process ends or re-executes itself, however that happens."""

    def __init__(self, database: Path) -> None:
        self.path = database.with_name(database.name + ".lock")
        self._fd: int | None = None

    def __enter__(self) -> "InstanceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)  # the first start ever: the database comes later
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = os.pread(fd, 32, 0).decode(errors="replace").strip()
            os.close(fd)
            raise AlreadyRunning(f"another orchestrator (pid {holder or 'unknown'}) is already using "
                                 f"{self.path.with_suffix('')}; restart it with `cloudctl restart`") from None
        os.ftruncate(fd, 0)
        os.pwrite(fd, str(os.getpid()).encode(), 0)
        self._fd = fd
        return self

    def __exit__(self, kind: type[BaseException] | None, value: BaseException | None,
                 traceback: TracebackType | None) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def holder(self) -> int | None:
        """The pid of the daemon that holds it right now, if there is one."""
        try:
            with self:
                return None
        except AlreadyRunning:
            try:
                return int(self.path.read_text())
            except ValueError:
                return None


def _new_code_works() -> bool:
    """Don't give up a working daemon for one that can't even be imported."""
    check = subprocess.run([sys.executable, "-c", "import orchestrator.cli"], capture_output=True, text=True)
    if check.returncode != 0:
        log.error("not restarting, the new code doesn't load:\n%s", check.stderr.strip()[-2000:])
    return check.returncode == 0


def serve(app: OrchestratorApp, server: WebServer) -> None:
    """Run until a signal says otherwise. After a SIGHUP this doesn't return."""
    restart = threading.Event()

    def stop(signum: int, frame: FrameType | None) -> None:
        def shut_down() -> None:  # not in the main thread, which is the one serving
            if signum == signal.SIGHUP:
                if not _new_code_works():
                    return
                restart.set()
            server.stop_ticking.set()  # no new tick
            server.shutdown()
        threading.Thread(target=shut_down, daemon=True).start()

    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, stop)
    host, port = server.server_address[:2]
    announce(app.store, {"pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat(),
                         "url": f"http://{str(host)}:{port}",
                         "reattached": app.running_cpu_jobs()})
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.stop_ticking.set()
    server.server_close()
    if restart.is_set():
        server.scheduler_thread.join(LAST_TICK_S)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # survives the exec: a second one mustn't kill us halfway
        log.info("restarting as %s", sys.orig_argv)
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])

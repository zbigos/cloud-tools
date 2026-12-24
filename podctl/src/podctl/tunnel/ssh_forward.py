"""The SSH side of ``podctl model tunnel`` and ``podctl model claude``.

``SSHForward`` keeps one ``ssh -N -L`` running and restarts it on the same local
port when it dies. ``open_tunnel`` puts the logging proxy in front of it; the
proxy holds requests for a moment while ssh reconnects.
"""

from __future__ import annotations

import errno
import signal
import subprocess
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from itertools import chain, repeat
from types import FrameType
from typing import IO

from ..providers.base import ProviderError
from ..ssh import SSHTarget
from .ports import free_port, wait_for_port
from .proxy import TunnelProxy

RECONNECT_WAIT = 10.0  # how long a request waits for ssh to come back before it gets a 502
BACKOFF = (0.5, 1, 2, 5, 10, 30)  # seconds between attempts; the last one repeats

# ssh keeps the first value it sees, so these win over SSHTarget.base_args().
_FORWARD_OPTIONS = [
    "-o", "ExitOnForwardFailure=yes",
    "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",  # notice a dead link in 30 s
]


class SSHForward:
    """``127.0.0.1:<port>`` on this machine -> ``127.0.0.1:<remote_port>`` on the pod."""

    def __init__(self, target: SSHTarget, remote_port: int, *, say: Callable[[str], None],
                 stderr: IO[str] | None = None, backoff: Sequence[float] | None = None) -> None:
        self.port = free_port()
        self._say = say
        self._stderr = stderr
        self._backoff = backoff or BACKOFF
        args = target.base_args()
        self._args = [args[0], "-N", "-L", f"127.0.0.1:{self.port}:127.0.0.1:{remote_port}",
                      *_FORWARD_OPTIONS, *args[1:]]
        self._closing = threading.Event()
        self._lock = threading.Lock()  # guards "not closing, so start another ssh"
        self._proc: subprocess.Popen[bytes] | None = None
        self._supervisor = threading.Thread(target=self._supervise, daemon=True)

    def __enter__(self) -> "SSHForward":
        try:
            self._connect()
        except (RuntimeError, OSError) as e:
            self.close()
            raise ProviderError(str(e)) from e
        except BaseException:  # Ctrl-C while connecting
            self.close()
            raise
        self._supervisor.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def pid(self) -> int | None:
        """Process id of the current ssh; it changes with every reconnect."""
        return self._proc.pid if self._proc else None

    def close(self) -> None:
        """Stop ssh and the reconnecting. Safe to call more than once."""
        with self._lock:
            self._closing.set()
        self._stop_ssh()
        if self._supervisor.is_alive():
            self._supervisor.join(timeout=5)

    def _connect(self) -> None:
        """Start ssh and wait for its port. Raises RuntimeError or TimeoutError."""
        with self._lock:
            if self._closing.is_set():
                raise RuntimeError("the tunnel is closing")
            # Own session: Ctrl-C in the terminal must not reach ssh while claude runs.
            self._proc = subprocess.Popen(self._args, stdin=subprocess.DEVNULL, stderr=self._stderr,
                                          start_new_session=True)
        wait_for_port(self.port, proc=self._proc)

    def _stop_ssh(self) -> None:
        """Terminate ssh, and kill it if it is still there after 5 s."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def _supervise(self) -> None:
        """Runs in a thread: whenever ssh exits, start it again until it works or we are closing."""
        while self._proc is not None:
            status = self._proc.wait()
            if self._closing.is_set():
                return
            self._say(f"ssh tunnel lost (ssh exited with status {status}), reconnecting")
            for delay in chain(self._backoff, repeat(self._backoff[-1])):
                if self._closing.wait(delay):
                    return
                try:
                    self._connect()
                except (RuntimeError, TimeoutError, OSError) as e:
                    self._stop_ssh()
                    if not self._closing.is_set():
                        self._say(f"still no ssh tunnel: {e}")
                else:
                    self._say("ssh tunnel reconnected")
                    break


@contextmanager
def exit_on_signals() -> Iterator[None]:
    """Let SIGTERM and SIGHUP unwind the stack, so ssh and temp files are cleaned up."""
    def leave(signum: int, frame: FrameType | None) -> None:
        raise SystemExit(128 + signum)

    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) == signal.SIG_DFL:  # leave nohup's SIG_IGN alone
                previous[sig] = signal.signal(sig, leave)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def open_tunnel(target: SSHTarget, remote_port: int, *, local_port: int = 0, say: Callable[[str], None],
                log_requests: bool = True, ssh_stderr: IO[str] | None = None) -> Iterator[int]:
    """Yield the local port (``local_port``, or a free one for 0) of a logging proxy to the pod."""
    with exit_on_signals():
        try:
            proxy = TunnelProxy(local_port, 0, say=say, log_requests=log_requests, backend_wait=RECONNECT_WAIT)
        except OSError as e:
            if e.errno == errno.EADDRINUSE:
                raise ProviderError(f"local port {local_port} is already in use; pick another with --local-port") from e
            raise ProviderError(f"cannot listen on local port {local_port}: {e}") from e
        try:
            with SSHForward(target, remote_port, say=say, stderr=ssh_stderr) as forward:
                proxy.backend_port = forward.port
                threading.Thread(target=proxy.serve_forever, args=(0.1,), daemon=True).start()
                try:
                    yield proxy.server_address[1]
                finally:
                    proxy.shutdown()
        finally:
            proxy.server_close()

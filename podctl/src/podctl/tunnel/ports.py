"""Local TCP ports: finding a free one, and waiting until one accepts connections."""

from __future__ import annotations

import socket
import subprocess
import time


def free_port(host: str = "127.0.0.1") -> int:
    """A port nobody uses right now. Another process can still take it before you do."""
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def wait_for_port(port: int, *, timeout: float = 30, proc: subprocess.Popen[bytes] | None = None,
                  host: str = "127.0.0.1") -> None:
    """Wait until something accepts connections on ``port`` (the ssh -L)."""
    deadline = time.monotonic() + timeout
    while True:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"ssh tunnel exited (status {proc.returncode}) before forwarding was ready")
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"ssh tunnel not forwarding on {host}:{port} after {timeout:.0f}s") from None
            time.sleep(0.1)

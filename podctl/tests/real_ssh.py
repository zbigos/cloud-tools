"""A real ``sshd`` for tests, and a relay in front of it whose connections can be broken."""

import os
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

needs_sshd = pytest.mark.skipif(not (shutil.which("sshd") or os.path.exists("/usr/sbin/sshd")) or os.geteuid() != 0,
                                reason="needs sshd and root")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def running_sshd(folder: Path, env: str = "") -> Iterator[int]:
    """An sshd with a new host key. ``folder/id`` logs in, and ``folder/home`` is its HOME."""
    port = free_port()
    (folder / "home").mkdir(exist_ok=True)
    host_key = folder / f"hostkey-{port}"
    for key in (host_key, folder / "id"):
        if not key.exists():
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key], check=True)
    cfg = folder / f"sshd_config-{port}"
    cfg.write_text(f"Port {port}\nListenAddress 127.0.0.1\nHostKey {host_key}\n"
                   f"AuthorizedKeysFile {folder}/id.pub\nStrictModes no\nPasswordAuthentication no\n"
                   f"PermitRootLogin prohibit-password\nPidFile none\nUsePAM no\n"
                   f"SetEnv HOME={folder}/home {env}\n")
    os.makedirs("/run/sshd", exist_ok=True)
    proc = subprocess.Popen(["/usr/sbin/sshd", "-D", "-e", "-f", str(cfg)], stderr=subprocess.DEVNULL)
    try:
        for _ in range(250):
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close()
                break
            except OSError:
                time.sleep(0.02)
        yield port
    finally:
        proc.terminate()
        proc.wait()


class Relay:
    """Forwards TCP connections to ``upstream``.

    ``refuse`` closes new connections at once. ``frozen`` keeps them open and forwards nothing.
    ``cut_at`` cuts whenever that many bytes went to the client in total. ``trip`` is asked before
    data goes to the client: when it says yes, that data is lost and the connection is cut, once.
    """

    def __init__(self, upstream: int) -> None:
        self.upstream = upstream
        self.refuse = self.frozen = False
        self.cut_at: list[int] = []
        self.trip: Callable[[], bool] | None = None
        self.cuts = 0
        self._sent = 0
        self._open: list[socket.socket] = []
        self._lock = threading.Lock()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = int(self._listener.getsockname()[1])
        threading.Thread(target=self._accept, daemon=True).start()

    def cut(self) -> None:
        """Break every open connection."""
        self.cuts += 1
        with self._lock:
            for s in self._open:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            self._open.clear()

    def close(self) -> None:
        self._listener.close()
        self.cut()

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            try:
                if self.refuse:
                    raise OSError
                server = socket.create_connection(("127.0.0.1", self.upstream))
            except OSError:
                client.close()
                continue
            with self._lock:
                self._open += [client, server]
            threading.Thread(target=self._pump, args=(client, server, False), daemon=True).start()
            threading.Thread(target=self._pump, args=(server, client, True), daemon=True).start()

    def _pump(self, source: socket.socket, target: socket.socket, to_client: bool) -> None:
        try:
            while data := source.recv(4096):
                if self.frozen:
                    continue
                if to_client:
                    if self.trip and self.trip():
                        self.trip = None
                        self.cut()
                        return
                    self._sent += len(data)
                target.sendall(data)
                if to_client and self.cut_at and self._sent >= self.cut_at[0]:
                    self.cut_at.pop(0)
                    self.cut()
        except OSError:
            pass
        finally:
            for s in (source, target):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

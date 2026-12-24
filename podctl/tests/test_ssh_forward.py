"""The tunnel survives a dying ssh: the forward against a real local sshd, the
CLI against a fake `ssh`, and the proxy against a server that hangs up."""

import http.client
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fake_pod import SSH, Stub, alive, model_server, wait_until, write_command, write_config

from podctl import ssh
from podctl.providers.base import ProviderError
from podctl.ssh import SSHTarget
from podctl.tunnel import ssh_forward
from podctl.tunnel.ports import free_port
from podctl.tunnel.proxy import TunnelProxy
from podctl.tunnel.ssh_forward import SSHForward, open_tunnel

SSHD = "/usr/sbin/sshd"
needs_sshd = pytest.mark.skipif(not os.path.exists(SSHD) or os.geteuid() != 0 or not shutil.which("ssh"),
                                reason="needs sshd and root")


@pytest.fixture
def stub() -> Iterator[Stub]:
    with model_server(Stub()) as s:
        yield s


@pytest.fixture
def target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SSHTarget:
    monkeypatch.setattr(ssh, "STATE_DIR", tmp_path / "state")
    for name in ("host", "id"):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(tmp_path / name)], check=True)
    (tmp_path / "id.pub").rename(tmp_path / "authorized")
    return SSHTarget("127.0.0.1", free_port(), "root", tmp_path / "id", "pod1")


@contextmanager
def sshd(target: SSHTarget) -> Iterator[None]:
    folder = target.key_path.parent
    options = [f"ListenAddress=127.0.0.1:{target.port}", f"HostKey={folder}/host", "StrictModes=no", "UsePAM=no",
               f"AuthorizedKeysFile={folder}/authorized", f"PidFile={folder}/pid", "PermitRootLogin=yes"]
    os.makedirs("/run/sshd", exist_ok=True)
    proc = subprocess.Popen([SSHD, "-D", "-e", "-f", "/dev/null", *(x for o in options for x in ("-o", o))],
                            stderr=subprocess.DEVNULL)

    def listening() -> bool:
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", target.port)) == 0

    try:
        wait_until(listening)
        yield
    finally:
        proc.terminate()
        proc.wait()


def status(port: int) -> int:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=20) as reply:
            return reply.status
    except urllib.error.HTTPError as e:
        return e.code


@needs_sshd
def test_ssh_is_restarted_on_the_same_port(stub: Stub, target: SSHTarget) -> None:
    said: list[str] = []
    with sshd(target), SSHForward(target, stub.port, say=said.append, backoff=[0.05]) as forward:
        port, first = forward.port, forward.pid
        assert first and status(port) == 200
        for _ in range(2):  # more than once
            before = forward.pid
            assert before
            os.kill(before, signal.SIGKILL)
            wait_until(lambda: forward.pid != before and "reconnected" in said[-1])
        assert forward.port == port and status(port) == 200
        last = forward.pid
    assert "ssh tunnel lost" in said[0] and said[1] == "ssh tunnel reconnected"
    assert last and not alive(last)


@needs_sshd
def test_requests_wait_for_the_pod_to_come_back(stub: Stub, target: SSHTarget,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[str] = []
    monkeypatch.setattr(ssh_forward, "BACKOFF", [0.05])
    server = sshd(target)
    server.__enter__()
    with open_tunnel(target, stub.port, say=said.append) as port:
        assert status(port) == 200
        server.__exit__(None, None, None)
        subprocess.run(["pkill", "-f", f"ssh .*{target.key_path}"], check=True)
        wait_until(lambda: any("still no ssh tunnel" in s for s in said))  # an attempt has failed
        got: list[int] = []
        waiting = threading.Thread(target=lambda: got.append(status(port)))
        waiting.start()
        with sshd(target):
            waiting.join(timeout=20)
        assert got == [200]


@needs_sshd
def test_first_connection_failing_is_an_error(stub: Stub, target: SSHTarget) -> None:
    with pytest.raises(ProviderError, match="ssh tunnel exited"):
        with SSHForward(target, stub.port, say=print):  # nothing listens on target.port
            pass


def test_tunnel_command_recovers_and_cleans_up(stub: Stub, tmp_path: Path) -> None:
    write_command(tmp_path, "ssh", SSH)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "HOME": str(tmp_path), "FAKE_LOG": str(tmp_path),
           "FAKE_POD_PORT": str(stub.port), "FAKE_READ_KEY": "r", "FAKE_WRITE_KEY": "w"}
    podctl = [sys.executable, "-m", "podctl.cli", "--config", str(write_config(tmp_path))]
    created = subprocess.run([*podctl, "create", "--shape", "cpu-2-4", "--image", "i", "-y"], env=env,
                             capture_output=True, text=True).stdout
    port, output = free_port(), tmp_path / "stderr"
    with output.open("w") as stderr:
        tunnel = subprocess.Popen([*podctl, "model", "tunnel", created.split()[0], "--local-port", str(port)],
                                  env=env, stderr=stderr)

    def ssh() -> int:
        return int(subprocess.run(["pgrep", "-P", str(tunnel.pid)], capture_output=True, text=True).stdout or 0)

    try:
        wait_until(lambda: f"http://localhost:{port}/v1" in output.read_text())
        first = ssh()
        os.kill(first, signal.SIGKILL)
        wait_until(lambda: "ssh tunnel lost" in output.read_text())
        assert status(port) == 200  # held back until ssh was there again
        second = ssh()
        assert second != first
    finally:
        tunnel.terminate()
        code = tunnel.wait(timeout=20)
    assert code == 128 + signal.SIGTERM and not alive(second)
    line = (tmp_path / "ssh.log").read_text()
    assert "ExitOnForwardFailure=yes" in line and "ServerAliveCountMax=3" in line


@contextmanager
def rude_server() -> Iterator[int]:
    """Reads a request, then resets the connection."""
    listener = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        try:
            while True:
                conn, _ = listener.accept()
                conn.recv(65536)
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\0\0\0\0\0\0\0")
                conn.close()
        except OSError:
            pass

    threading.Thread(target=serve, daemon=True).start()
    try:
        yield listener.getsockname()[1]
    finally:
        listener.close()


def test_ssh_dying_mid_request_is_a_502_not_a_hang() -> None:
    with rude_server() as backend, TunnelProxy(0, backend, say=lambda m: None) as proxy:
        threading.Thread(target=proxy.serve_forever, args=(0.01,), daemon=True).start()
        conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=5)
        conn.request("POST", "/v1/messages", body=b"{}")
        assert conn.getresponse().status == 502
        proxy.shutdown()

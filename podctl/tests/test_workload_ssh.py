"""End-to-end `podctl run` against a real local sshd, via the fake provider:
create -> wait -> ssh -> upload -> exec -> download -> destroy."""

import getpass
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from click.testing import CliRunner

from podctl import ssh, workload
from podctl.cli import main

pytestmark = pytest.mark.skipif(not (shutil.which("sshd") or os.path.exists("/usr/sbin/sshd")) or os.geteuid() != 0,
                                reason="needs sshd and root")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def sshd(tmp_path: Path) -> Iterator[int]:
    port = free_port()
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", tmp_path / "hostkey"], check=True)
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", tmp_path / "id"], check=True)
    (tmp_path / "auth").write_text((tmp_path / "id.pub").read_text())
    os.chmod(tmp_path / "auth", 0o600)
    cfg = tmp_path / "sshd_config"
    cfg.write_text(f"Port {port}\nListenAddress 127.0.0.1\nHostKey {tmp_path}/hostkey\n"
                   f"AuthorizedKeysFile {tmp_path}/auth\nStrictModes no\nPasswordAuthentication no\n"
                   f"PermitRootLogin prohibit-password\nPidFile {tmp_path}/pid\nUsePAM no\n")
    os.makedirs("/run/sshd", exist_ok=True)
    proc = subprocess.Popen(["/usr/sbin/sshd", "-D", "-e", "-f", str(cfg)], stderr=subprocess.DEVNULL)
    for _ in range(250):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.02)
    yield port
    proc.terminate()
    proc.wait()


def test_run_end_to_end(sshd: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote = tmp_path / "remote_workspace"
    for module in (ssh, workload):
        monkeypatch.setattr(module, "REMOTE_WORKDIR", str(remote))
    monkeypatch.setattr(ssh, "STATE_DIR", tmp_path / "state")
    state = tmp_path / "fake_state.json"
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'default_provider = "fake"\n[providers.fake]\nstate_file = "{state}"\n'
                   f'ssh_private_key = "{tmp_path}/id"\nssh_host = "127.0.0.1"\nssh_port = {sshd}\n'
                   f'ssh_user = "{getpass.getuser()}"\n')
    monkeypatch.setenv("PODCTL_CONFIG", str(cfg))
    monkeypatch.setenv("FAKE_READ_KEY", "r")
    monkeypatch.setenv("FAKE_WRITE_KEY", "w")

    job = tmp_path / "job"
    job.mkdir()
    (job / "main.py").write_text("import os\nos.makedirs('out', exist_ok=True)\n"
                                 "open('out/result.txt','w').write(str(sum(range(10**6))))\nprint('cores', os.cpu_count())\n")
    results = tmp_path / "results"

    r = CliRunner().invoke(main, ["run", "--shape", "cpu-2-4", "--image", "x", "-y", "--upload", str(job),
                                  "--download", "out", str(results), "--", "python3", "main.py"],
                           catch_exceptions=False)
    assert r.exit_code == 0, r.output
    assert (results / "out" / "result.txt").read_text() == str(sum(range(10**6)))
    assert "destroyed" in r.output
    assert state.read_text() == "[]"  # instance gone


def test_run_destroys_on_failure(sshd: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (ssh, workload):
        monkeypatch.setattr(module, "REMOTE_WORKDIR", str(tmp_path / "rw"))
    monkeypatch.setattr(ssh, "STATE_DIR", tmp_path / "state")
    state = tmp_path / "s.json"
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'default_provider = "fake"\n[providers.fake]\nstate_file = "{state}"\n'
                   f'ssh_private_key = "{tmp_path}/id"\nssh_host = "127.0.0.1"\nssh_port = {sshd}\n'
                   f'ssh_user = "{getpass.getuser()}"\n')
    monkeypatch.setenv("PODCTL_CONFIG", str(cfg))
    monkeypatch.setenv("FAKE_READ_KEY", "r")
    monkeypatch.setenv("FAKE_WRITE_KEY", "w")
    r = CliRunner().invoke(main, ["run", "--shape", "cpu-2-4", "--image", "x", "-y", "--", "exit 7"],
                           catch_exceptions=False)
    assert r.exit_code == 7 and state.read_text() == "[]"

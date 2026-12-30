"""End-to-end `podctl run` against a real local sshd, via the fake provider:
create -> wait -> ssh -> upload -> exec -> download -> destroy."""

import getpass
from collections.abc import Iterator
from pathlib import Path

import pytest
from click.testing import CliRunner
from real_ssh import needs_sshd, running_sshd

from podctl import ssh, workload
from podctl.cli import main

pytestmark = needs_sshd


@pytest.fixture
def sshd(tmp_path: Path) -> Iterator[int]:
    with running_sshd(tmp_path) as port:
        yield port


def test_run_end_to_end(sshd: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote = tmp_path / "remote_workspace"
    monkeypatch.setattr(workload, "REMOTE_WORKDIR", str(remote))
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
    monkeypatch.setattr(workload, "REMOTE_WORKDIR", str(tmp_path / "rw"))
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

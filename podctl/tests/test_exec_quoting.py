"""What `podctl exec` and `podctl run` hand to the remote shell."""

import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner
from fake_pod import write_config

from podctl import ssh, workload
from podctl.cli import main


QUOTING = pytest.mark.parametrize("command, output", [
    (["python3", "-c", "print(1, 2)"], "1 2\n"),       # several arguments arrive as given
    (["echo", "$HOME", "a  b", "*"], "$HOME a  b *\n"),
    (["echo one && echo two | tr a-z A-Z"], "one\nTWO\n"),  # one argument is a shell line
])


@QUOTING
def test_exec_quoting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str], output: str) -> None:
    lines: list[str] = []

    def ssh_exec(target: ssh.SSHTarget, line: str, *, cwd: str | None = None) -> int:
        lines.append(line)
        return 0

    monkeypatch.setattr(ssh, "ssh_exec", ssh_exec)
    monkeypatch.setenv("PODCTL_CONFIG", str(write_config(tmp_path)))
    monkeypatch.setenv("FAKE_READ_KEY", "r")
    monkeypatch.setenv("FAKE_WRITE_KEY", "w")
    created = CliRunner().invoke(main, ["create", "--shape", "cpu-2-4", "--image", "i", "-y"], catch_exceptions=False)
    pod = next(line.split()[1] for line in created.output.splitlines() if line.startswith("created "))
    r = CliRunner().invoke(main, ["exec", pod, "--", *command], catch_exceptions=False)
    assert r.exit_code == 0
    assert subprocess.run(["sh", "-c", lines[0]], capture_output=True, text=True).stdout == output


@QUOTING
def test_run_quoting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str], output: str) -> None:
    lines: list[str] = []

    def run(provider: object, spec: object, line: str, **kw: object) -> int:
        lines.append(line)
        return 0

    monkeypatch.setattr(workload, "run", run)
    monkeypatch.setenv("PODCTL_CONFIG", str(write_config(tmp_path)))
    monkeypatch.setenv("FAKE_READ_KEY", "r")
    r = CliRunner().invoke(main, ["run", "--shape", "cpu-2-4", "--image", "i", "-y", "--", *command],
                           catch_exceptions=False)
    assert r.exit_code == 0, r.output
    assert subprocess.run(["sh", "-c", lines[0]], capture_output=True, text=True).stdout == output

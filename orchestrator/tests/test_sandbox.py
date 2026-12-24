"""What a command in the real bwrap sandbox can and cannot reach."""

import pytest
from pathlib import Path

from orchestrator.agent.sandbox import BwrapSandbox, sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap not installed")


def test_exec_runs_in_workspace_and_persists(tmp_path: Path) -> None:
    sb = BwrapSandbox(tmp_path / "ws")
    result = sb.exec("pwd && echo hi > out.txt && cat out.txt")
    assert result.returncode == 0
    assert "/workspace" in result.stdout
    assert "hi" in result.stdout
    assert (tmp_path / "ws" / "out.txt").read_text() == "hi\n"


def test_system_files_are_read_only(tmp_path: Path) -> None:
    sb = BwrapSandbox(tmp_path / "ws")
    result = sb.exec("touch /etc/evil-marker")
    assert result.returncode != 0
    assert not (tmp_path / "etc").exists()


def test_no_network_connectivity(tmp_path: Path) -> None:
    sb = BwrapSandbox(tmp_path / "ws")
    result = sb.exec("python3 -c \"import socket; "
                     "socket.create_connection(('8.8.8.8', 53), timeout=3)\"")
    assert result.returncode != 0


def test_timeout_kills_process_group(tmp_path: Path) -> None:
    sb = BwrapSandbox(tmp_path / "ws")
    result = sb.exec("sleep 30", timeout_s=0.5)
    assert result.timed_out
    assert result.returncode == -1


def test_workspace_is_the_only_writable_root(tmp_path: Path) -> None:
    sb = BwrapSandbox(tmp_path / "ws")
    # /tmp is a fresh tmpfs: writes succeed but do not leak to the host.
    result = sb.exec("echo x > /tmp/scratch && cat /tmp/scratch")
    assert result.returncode == 0 and "x" in result.stdout
    assert not (tmp_path / "scratch").exists()

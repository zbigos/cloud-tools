"""Limits on what a sandboxed command can use, and on what the daemon keeps of it."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from orchestrator.cli import build_parser, sandbox_limits
from orchestrator.agent.sandbox import BwrapSandbox, SandboxLimits, sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap or prlimit not installed")

MB = 1024 * 1024
FORK = """
import os, signal
children = []
try:
    for _ in range(40):
        pid = os.fork()
        if pid == 0:
            signal.pause()
        children.append(pid)
    print("all")
except OSError:
    print("stopped at", len(children))
"""


def test_only_the_ends_of_a_long_output_are_kept(tmp_path: Path) -> None:
    sandbox = BwrapSandbox(tmp_path / "ws", limits=SandboxLimits(output_bytes=1000))
    result = sandbox.exec("echo first; head -c 5000000 /dev/zero | tr '\\0' x; echo last; echo oops >&2")
    assert result.stdout.startswith("first\nxxx") and result.stdout.endswith("xxxlast\n")
    assert "bytes left out" in result.stdout and len(result.stdout) < 2100
    assert result.stderr == "oops\n" and result.returncode == 0


def test_output_that_is_not_text_does_not_fail(tmp_path: Path) -> None:
    assert "\ufffd" in BwrapSandbox(tmp_path / "ws").exec("printf '\\377ok'").stdout


def test_memory_and_file_size_are_limited(tmp_path: Path) -> None:
    sandbox = BwrapSandbox(tmp_path / "ws", limits=SandboxLimits(memory_bytes=300 * MB, file_bytes=MB))
    assert "MemoryError" in sandbox.exec("python3 -c 'x = bytearray(400 * 1024 * 1024)'").stderr
    assert sandbox.exec("python3 -c 'x = bytearray(50 * 1024 * 1024)'").returncode == 0
    assert sandbox.exec("head -c 3000000 /dev/zero > big").returncode != 0
    assert (tmp_path / "ws" / "big").stat().st_size <= MB


def test_the_process_limit_counts_only_the_sandbox(tmp_path: Path) -> None:
    """The kernel exempts root, so as root the command runs as another user."""
    prefix: list[str] = []
    if os.getuid() == 0:
        prefix = ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups"]
        if shutil.which("setpriv") is None:
            pytest.skip("needs setpriv when run as root")
    # Not under tmp_path, which another user cannot enter. Nothing is written there.
    argv = [*prefix, *BwrapSandbox(tmp_path / "ws", limits=SandboxLimits(processes=10))
            ._argv(f"python3 -c '{FORK}'")]
    argv[argv.index("--bind")] = "--ro-bind"
    argv[argv.index(str(tmp_path / "ws"))] = "/usr"
    if "--nproc=10" not in argv:
        pytest.skip("kernel older than 5.14")
    # The same user runs more processes outside than the limit allows inside.
    outside = [subprocess.Popen([*prefix, "sleep", "60"]) for _ in range(15)]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        if "Operation not permitted" in result.stderr or "ermission denied" in result.stderr:
            pytest.skip("this machine does not let a normal user create namespaces")
        assert result.stdout.startswith("stopped at"), result
        assert int(result.stdout.split()[-1]) >= 5
        subprocess.run([*prefix, "sh", "-c", "true & true & wait"], check=True, timeout=60)
    finally:
        for process in outside:
            process.kill()
            process.wait()


def test_daemon_flags_set_the_limits() -> None:
    parse = build_parser().parse_args
    assert sandbox_limits(parse([])) == SandboxLimits()
    off = sandbox_limits(parse(["--sandbox-memory-gb", "0", "--sandbox-processes", "0",
                                "--sandbox-file-gb", "0"]))
    assert off.argv() == []

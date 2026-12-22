"""Sealed local sandboxes for agent work.

An agent may read, write and execute files *inside* its sandbox and
nowhere else, and it has no network connectivity at all. The sandbox is a
host directory (the agent's workspace) bind-mounted at ``/workspace`` inside
a namespace jail; everything else is read-only system files, a fresh
``/tmp`` and a minimal ``/dev``. There is no network namespace device, so
``socket`` calls fail outright rather than merely being filtered.

The default backend is bubblewrap (``bwrap``): user + mount + pid + ipc +
uts + network namespaces, no root required. A real hypervisor (QEMU with
``/dev/kvm``) can implement the same :class:`Sandbox` protocol later; the
agent runtime only talks to the protocol.

Only the workspace is writable, so a command that escapes ``/workspace``
cannot persist anything on the host. File reads/writes by the runtime go
through the same host directory, which is the same inode as ``/workspace``
inside the sandbox.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


class Sandbox(Protocol):
    """One sealed workspace an agent works in."""

    workspace: Path

    def exec(self, command: str, *, timeout_s: float = 60.0) -> ExecResult:
        """Run ``command`` (via ``sh -c``) inside the sandbox.

        On timeout the whole process group is killed and ``timed_out`` is
        set; the return code is then -1.
        """
        ...


def sandbox_available() -> bool:
    """True when the default (bubblewrap) backend can run here."""
    return shutil.which("bwrap") is not None


class BwrapSandbox:
    """Bubblewrap jail: workspace read-write, system read-only, no network.

    ``ro_binds`` adds read-only mounts of host paths at fixed guest paths
    (e.g. a scan the agent's tools read on its behalf, never directly).
    """

    def __init__(self, workspace: Path | str,
                 ro_binds: Iterable[tuple[Path | str, str]] = ()) -> None:
        if shutil.which("bwrap") is None:
            raise RuntimeError(
                "bwrap not found on PATH; install bubblewrap to run agent sandboxes")
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.ro_binds = [(str(host), guest) for host, guest in ro_binds]

    def _argv(self, command: str) -> list[str]:
        ws = str(self.workspace)
        argv = [
            "bwrap",
            "--unshare-all",          # user, mount, pid, ipc, uts, net
            "--die-with-parent", "--new-session",
            "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
            "--bind", ws, "/workspace",
        ]
        for host, guest in self.ro_binds:
            argv += ["--ro-bind", host, guest]
        argv += [
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/sbin", "/sbin",
            "--ro-bind", "/etc", "/etc",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--chdir", "/workspace",
            "sh", "-c", command,
        ]
        return argv

    def exec(self, command: str, *, timeout_s: float = 60.0) -> ExecResult:
        proc = subprocess.Popen(
            self._argv(command), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True)
        try:
            out, err = proc.communicate(timeout=timeout_s)
            return ExecResult(proc.returncode, out, err)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                out, err = proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                out, err = proc.communicate(timeout=10)
            return ExecResult(-1, out or "", err or "", timed_out=True)

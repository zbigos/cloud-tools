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
import re
import resource
import shutil
import signal
import subprocess
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol

GIB = 1024 ** 3


@dataclass
class ExecResult:
    """How a command ended. ``returncode`` is -1 if it was stopped at its timeout."""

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


@dataclass(frozen=True)
class SandboxLimits:
    """What one command may use. ``None`` means no limit.

    The kernel applies memory and file size to each process and each file, so
    they stop accidents, not a command that means harm. The process count
    covers the whole sandbox: since Linux 5.14 it is kept per user namespace,
    and every command gets its own. Two exceptions: the kernel never applies
    it to root, and before 5.14 it would count everything the daemon's user
    runs, so it is left out there.
    """

    memory_bytes: int | None = 4 * GIB
    processes: int | None = 512
    file_bytes: int | None = 2 * GIB
    # Of stdout and of stderr, this much is kept from the start and from the end.
    output_bytes: int = 1024 * 1024

    def argv(self) -> list[str]:
        """The command prefix that sets the limits, or nothing."""
        wanted = [("--as", self.memory_bytes, resource.RLIMIT_AS),
                  ("--fsize", self.file_bytes, resource.RLIMIT_FSIZE)]
        if _kernel_version() >= (5, 14):
            wanted.append(("--nproc", self.processes, resource.RLIMIT_NPROC))
        options = []
        for option, value, kind in wanted:
            if value is not None:
                hard = resource.getrlimit(kind)[1]  # only root could go above it
                options.append(f"{option}={value if hard == resource.RLIM_INFINITY else min(value, hard)}")
        return ["prlimit", *options] if options else []


def _kernel_version() -> tuple[int, int]:
    match = re.match(r"(\d+)\.(\d+)", os.uname().release)
    return (int(match[1]), int(match[2])) if match else (0, 0)


class CappedOutput:
    """Reads a pipe to its end but keeps only the first and last ``limit`` bytes.

    The command never blocks on a full pipe, and the daemon's memory use does
    not depend on how much it prints.
    """

    def __init__(self, stream: IO[bytes], limit: int) -> None:
        self._stream, self._limit = stream, limit
        self._head, self._tail, self._total = bytearray(), bytearray(), 0
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        while chunk := os.read(self._stream.fileno(), 65536):
            self._total += len(chunk)
            room = self._limit - len(self._head)
            self._head += chunk[:room]
            self._tail += chunk[room:]
            if len(self._tail) > 2 * self._limit:
                del self._tail[:-self._limit]

    def text(self) -> str:
        """The output, once the command has ended. Waits for the last of it."""
        self._thread.join(timeout=10)
        if not self._thread.is_alive():
            self._stream.close()
        tail = bytes(self._tail[-self._limit:]) if self._tail else b""
        missing = self._total - len(self._head) - len(tail)
        middle = f"\n...[{missing} bytes left out]...\n".encode() if missing > 0 else b""
        return (bytes(self._head) + middle + tail).decode("utf-8", errors="replace")


def sandbox_available() -> bool:
    """True when the default (bubblewrap) backend can run here."""
    return shutil.which("bwrap") is not None and shutil.which("prlimit") is not None


class BwrapSandbox:
    """Bubblewrap jail: workspace read-write, system read-only, no network.

    ``ro_binds`` adds read-only mounts of host paths at fixed guest paths
    (e.g. a scan the agent's tools read on its behalf, never directly).
    """

    def __init__(self, workspace: Path | str,
                 ro_binds: Iterable[tuple[Path | str, str]] = (),
                 limits: SandboxLimits = SandboxLimits()) -> None:
        for tool, package in (("bwrap", "bubblewrap"), ("prlimit", "util-linux")):
            if shutil.which(tool) is None:
                raise RuntimeError(
                    f"{tool} not found on PATH; install {package} to run agent sandboxes")
        self.limits = limits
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
            *self.limits.argv(), "sh", "-c", command,
        ]
        return argv

    def exec(self, command: str, *, timeout_s: float = 60.0) -> ExecResult:
        """See :meth:`Sandbox.exec`. Long output loses its middle, see :class:`SandboxLimits`."""
        proc = subprocess.Popen(
            self._argv(command), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True)
        assert proc.stdout is not None and proc.stderr is not None  # both are pipes
        out = CappedOutput(proc.stdout, self.limits.output_bytes)
        err = CappedOutput(proc.stderr, self.limits.output_bytes)
        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                    proc.wait(timeout=10)
                    break
                except ProcessLookupError:
                    break
                except subprocess.TimeoutExpired:
                    continue
        return ExecResult(-1 if timed_out else proc.returncode, out.text(), err.text(), timed_out)

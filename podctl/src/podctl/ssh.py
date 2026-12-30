"""Commands over plain OpenSSH. Provider-agnostic: anything that yields
an :class:`Instance` with ``ssh`` set works.

Host keys: pods are ephemeral and IP:port pairs get reused, so each instance
gets its own known_hosts file (trust-on-first-use per instance, strict after).
"""

from __future__ import annotations

import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .models import Instance
from .providers.base import ProviderError

STATE_DIR = Path("~/.cache/podctl").expanduser()


@dataclass
class SSHTarget:
    """How to reach one instance: address, user, private key, and its id for the known_hosts file."""

    host: str
    port: int
    user: str
    key_path: Path
    instance_id: str

    @classmethod
    def from_instance(cls, inst: Instance, key_path: str | Path) -> "SSHTarget":
        """Raises ProviderError if the instance has no SSH endpoint (yet)."""
        if inst.ssh is None:
            raise ProviderError(f"{inst.id} has no SSH endpoint (no public IP / port 22 mapping yet?)")
        return cls(inst.ssh.host, inst.ssh.port, inst.ssh.user, Path(key_path).expanduser(), inst.id)

    def known_hosts(self) -> Path:
        """This instance's own known_hosts file. Creates its folder."""
        p = STATE_DIR / "known_hosts.d" / self.instance_id
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def base_args(self, *, batch: bool = True, alive_s: int = 30) -> list[str]:
        """The ssh command line up to the host; append the remote command. ``batch`` forbids prompts.
        ssh gives up on a connection that is silent for three times ``alive_s`` seconds."""
        args = [
            "ssh", "-p", str(self.port), "-i", str(self.key_path),
            "-o", "IdentitiesOnly=yes",
            "-o", f"UserKnownHostsFile={self.known_hosts()}",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=10",
            "-o", f"ServerAliveInterval={alive_s}",
        ]
        if batch:
            args += ["-o", "BatchMode=yes"]
        return args + [f"{self.user}@{self.host}"]


def wait_for_ssh(t: SSHTarget, timeout: float = 300, interval: float = 5) -> None:
    """Try to log in every ``interval`` seconds. Raises TimeoutError, with ssh's last message."""
    deadline = time.monotonic() + timeout
    while True:
        r = subprocess.run(t.base_args() + ["true"], capture_output=True, text=True)
        if r.returncode == 0:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(f"ssh to {t.host}:{t.port} not ready after {timeout:.0f}s: {r.stderr.strip()[-200:]}")
        time.sleep(interval)


def ssh_exec(t: SSHTarget, command: str, *, cwd: str | None = None, tty: bool = False) -> int:
    """Run a shell line on the instance with our stdin, stdout and stderr. Returns its exit code
    (255 if ssh itself failed). ``command`` is not quoted, ``cwd`` is."""
    remote = f"cd {shlex.quote(cwd)} && {command}" if cwd else command
    args = t.base_args(batch=not tty)
    if tty:
        args.insert(1, "-t")
    return subprocess.run(args + [remote]).returncode


def ssh_interactive(t: SSHTarget) -> int:
    """A login shell on this terminal. Returns its exit code."""
    return subprocess.run(t.base_args(batch=False)).returncode

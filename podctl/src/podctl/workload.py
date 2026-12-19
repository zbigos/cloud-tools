"""Run workloads on instances over plain OpenSSH. Provider-agnostic: anything
that yields an :class:`Instance` with ``ssh`` set works.

Host keys: pods are ephemeral and IP:port pairs get reused, so each instance
gets its own known_hosts file (trust-on-first-use per instance, strict after).
"""

from __future__ import annotations

import logging
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .models import Instance, InstanceSpec
from .providers.base import Provider, ProviderError

log = logging.getLogger(__name__)

STATE_DIR = Path("~/.cache/podctl").expanduser()
REMOTE_WORKDIR = "/workspace/job"

# Start command for images that don't ship an SSH server. Debian/Ubuntu or
# Alpine. Key-only root login; keeps the container alive afterwards.
SSH_BOOTSTRAP = r"""
set -e
if ! command -v sshd >/dev/null 2>&1 && [ ! -x /usr/sbin/sshd ]; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-server >/dev/null
  elif command -v apk >/dev/null 2>&1; then
    apk add --no-cache openssh >/dev/null
  else
    echo "podctl: no package manager to install sshd" >&2; exit 1
  fi
fi
mkdir -p /root/.ssh /run/sshd "$PODCTL_WORKDIR"
chmod 700 /root/.ssh
printf '%s\n' "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A >/dev/null
/usr/sbin/sshd -o PermitRootLogin=prohibit-password -o PasswordAuthentication=no
echo "podctl: sshd up"
exec sleep infinity
""".strip()


def ssh_bootstrap_cmd() -> list[str]:
    return ["bash", "-c", SSH_BOOTSTRAP]


@dataclass
class SSHTarget:
    host: str
    port: int
    user: str
    key_path: Path
    instance_id: str

    @classmethod
    def from_instance(cls, inst: Instance, key_path: str | Path) -> "SSHTarget":
        if inst.ssh is None:
            raise ProviderError(f"{inst.id} has no SSH endpoint (no public IP / port 22 mapping yet?)")
        return cls(inst.ssh.host, inst.ssh.port, inst.ssh.user, Path(key_path).expanduser(), inst.id)

    def known_hosts(self) -> Path:
        p = STATE_DIR / "known_hosts.d" / self.instance_id
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def base_args(self, *, batch: bool = True) -> list[str]:
        args = [
            "ssh", "-p", str(self.port), "-i", str(self.key_path),
            "-o", "IdentitiesOnly=yes",
            "-o", f"UserKnownHostsFile={self.known_hosts()}",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=30",
        ]
        if batch:
            args += ["-o", "BatchMode=yes"]
        return args + [f"{self.user}@{self.host}"]


def wait_for_ssh(t: SSHTarget, timeout: float = 300, interval: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while True:
        r = subprocess.run(t.base_args() + ["true"], capture_output=True, text=True)
        if r.returncode == 0:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(f"ssh to {t.host}:{t.port} not ready after {timeout:.0f}s: {r.stderr.strip()[-200:]}")
        time.sleep(interval)


def ssh_exec(t: SSHTarget, command: str, *, cwd: str | None = None, tty: bool = False) -> int:
    remote = f"cd {shlex.quote(cwd)} && {command}" if cwd else command
    args = t.base_args(batch=not tty)
    if tty:
        args.insert(1, "-t")
    return subprocess.run(args + [remote]).returncode


def ssh_interactive(t: SSHTarget) -> int:
    return subprocess.run(t.base_args(batch=False)).returncode


def upload_dir(t: SSHTarget, local: Path, remote: str | None = None) -> None:
    """tar | ssh: needs only tar on both ends (no rsync/scp/sftp-server)."""
    remote = remote or REMOTE_WORKDIR
    local = Path(local).expanduser()
    if not local.is_dir():
        raise FileNotFoundError(local)
    tar = subprocess.Popen(["tar", "czf", "-", "-C", str(local), "."], stdout=subprocess.PIPE)
    r = subprocess.run(
        t.base_args() + [f"mkdir -p {shlex.quote(remote)} && tar xzf - -C {shlex.quote(remote)}"],
        stdin=tar.stdout,
    )
    tar.stdout.close()
    if tar.wait() != 0 or r.returncode != 0:
        raise ProviderError(f"upload of {local} failed")


def download_path(t: SSHTarget, remote: str, local: Path) -> None:
    local = Path(local).expanduser()
    local.mkdir(parents=True, exist_ok=True)
    rdir, rname = (remote.rsplit("/", 1) + [""])[:2] if "/" in remote else (".", remote)
    ssh = subprocess.Popen(
        t.base_args() + [f"tar czf - -C {shlex.quote(rdir or '/')} {shlex.quote(rname)}"], stdout=subprocess.PIPE
    )
    r = subprocess.run(["tar", "xzf", "-", "-C", str(local)], stdin=ssh.stdout)
    ssh.stdout.close()
    if ssh.wait() != 0 or r.returncode != 0:
        raise ProviderError(f"download of {remote} failed")


def _sigterm_as_interrupt():
    def h(signum, frame):
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, h)
    except ValueError:  # not main thread
        pass


def run(
    provider: Provider,
    spec: InstanceSpec,
    command: str,
    *,
    key_path: str | Path,
    upload: Path | None = None,
    download: tuple[str, Path] | None = None,
    keep: bool = False,
    boot_timeout: float = 600,
    say: Callable[[str], None] = lambda m: print(m, file=sys.stderr),
) -> int:
    """Create -> wait -> (upload) -> exec -> (download) -> destroy.

    The instance is destroyed in ``finally`` (also on Ctrl-C / SIGTERM / errors)
    unless ``keep=True``. Returns the remote command's exit code.
    """
    _sigterm_as_interrupt()
    inst = provider.create_instance(spec)
    say(f"created {inst.id} ({inst.shape}, ${inst.cost_per_hr or '?'}/hr)")
    try:
        last = [None]

        def poll(i: Instance):
            if i.raw_status != last[0]:
                say(f"  {i.id}: {i.raw_status}")
                last[0] = i.raw_status

        inst = provider.wait_until_usable(inst.id, require_ssh=True, timeout=boot_timeout, on_poll=poll)
        t = SSHTarget.from_instance(inst, key_path)
        say(f"  waiting for ssh {t.user}@{t.host}:{t.port}")
        wait_for_ssh(t, timeout=boot_timeout)
        if upload:
            say(f"  uploading {upload} -> {REMOTE_WORKDIR}")
            upload_dir(t, upload)
        else:
            ssh_exec(t, f"mkdir -p {REMOTE_WORKDIR}")
        say(f"  $ {command}")
        t0 = time.monotonic()
        rc = ssh_exec(t, command, cwd=REMOTE_WORKDIR)
        say(f"  exit {rc} after {time.monotonic() - t0:.1f}s")
        if download:
            remote, local = download
            say(f"  downloading {remote} -> {local}")
            download_path(t, remote if remote.startswith("/") else f"{REMOTE_WORKDIR}/{remote}", local)
        return rc
    finally:
        if keep:
            say(f"keeping {inst.id} (remember: podctl destroy {inst.id})")
        else:
            try:
                provider.destroy_instance(inst.id)
                say(f"destroyed {inst.id}")
            except Exception as e:
                say(f"!! FAILED to destroy {inst.id}: {e}\n!! it is still billing; run: podctl destroy {inst.id}")
                raise

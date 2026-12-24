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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from types import FrameType
from typing import Any

from .credentials import CredentialError
from .events import EventLog
from .models import Instance, InstanceSpec
from .providers.base import NotFound, OutcomeUnknown, Provider, ProviderError, unique_name

log = logging.getLogger(__name__)

STATE_DIR = Path("~/.cache/podctl").expanduser()
REMOTE_WORKDIR = "/workspace/job"


def script(name: str) -> str:
    """A shell script shipped in ``podctl/scripts/``."""
    return resources.files("podctl").joinpath("scripts", name).read_text()

def ssh_bootstrap() -> str:
    """Shell that installs/starts sshd with $PUBLIC_KEY, then returns."""
    return script("ssh-bootstrap.sh")


def ssh_bootstrap_cmd() -> list[str]:
    """Start command for images without an SSH server: sshd, then keep the container alive."""
    return ["bash", "-c", ssh_bootstrap() + "\nexec sleep infinity\n"]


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
    if tar.stdout:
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
    if ssh.stdout:
        ssh.stdout.close()
    if ssh.wait() != 0 or r.returncode != 0:
        raise ProviderError(f"download of {remote} failed")


class _InterruptOnce:
    """The first SIGINT, SIGTERM or SIGHUP becomes a KeyboardInterrupt. Later ones, and
    any that arrive once cleanup began, are ignored: they must not abort the destroy."""

    def __init__(self, say: Callable[[str], None]):
        self._say = say
        self._armed = True
        self._old: dict[signal.Signals, Any] = {}

    def __enter__(self) -> "_InterruptOnce":
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            try:
                self._old[sig] = signal.signal(sig, self._on_signal)
            except ValueError:  # not the main thread
                break
        return self

    def __exit__(self, *exc: object) -> None:
        for sig, handler in self._old.items():
            signal.signal(sig, handler)

    def disarm(self) -> None:
        self._armed = False

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        if self._armed:
            self._armed = False
            raise KeyboardInterrupt
        self._say("  cleaning up the pod first, please wait")


def _claim_name(provider: Provider, spec: InstanceSpec) -> None:
    """Make sure the pod can be found by name if the create call goes wrong."""
    if not spec.name:
        spec.name = unique_name()
    elif taken := provider.find_by_name(spec.name):
        raise ProviderError(f"a pod named {spec.name!r} already exists ({taken[0].id}); destroy it or pick another name")


def _maybe_created(exc: BaseException | None) -> bool:
    """Could the pod exist although the create call raised ``exc``?"""
    if isinstance(exc, OutcomeUnknown):
        return True
    if isinstance(exc, ProviderError):
        return (exc.status or 0) >= 500
    return not isinstance(exc, (CredentialError, ValueError))


def _find_lost(provider: Provider, name: str, exc: BaseException | None) -> list[Instance]:
    """Pods called ``name`` after a failed create. Raises if it matters and we can't tell."""
    unsure = _maybe_created(exc)
    error: Exception | None = None
    for attempt in range(5 if unsure else 1):
        if attempt:
            time.sleep(provider.lookup_delay)
        try:
            if found := provider.find_by_name(name):
                return found
            error = None
        except Exception as e:
            error = e
    if error and unsure:
        raise error
    return []


def run(
    provider: Provider,
    spec: InstanceSpec,
    command: str,
    *,
    key_path: str | Path,
    upload: Path | None = None,
    downloads: Sequence[tuple[str, Path]] = (),
    keep: bool = False,
    boot_timeout: float = 600,
    say: Callable[[str], None] = lambda m: print(m, file=sys.stderr),
    events: EventLog | None = None,
) -> int:
    """Create -> wait -> (upload) -> exec -> (download) -> destroy.

    The instance is destroyed whatever happens (Ctrl-C, SIGTERM, errors, a create call
    that timed out but went through) unless ``keep=True``. Returns the command's exit code.
    """
    events = events or EventLog()
    inst: Instance | None = None
    failure: BaseException | None = None
    with _InterruptOnce(say) as interrupts:
        _claim_name(provider, spec)
        events.emit("creating", name=spec.name, must=True)
        try:
            inst = provider.create_instance(spec)
            events.emit("created", id=inst.id, name=inst.name, shape=inst.shape or spec.shape,
                        cost_per_hr=inst.cost_per_hr, stop_at=inst.stop_at)
            say(f"created {inst.id} ({inst.shape}, ${inst.cost_per_hr or '?'}/hr)")
            rc = _use(provider, inst, command, key_path, upload, downloads, boot_timeout, say, events)
            interrupts.disarm()
            return rc
        except BaseException as e:
            failure = e
            raise
        finally:
            interrupts.disarm()
            _cleanup(provider, spec, inst, failure, keep, say, events)


def _use(provider: Provider, inst: Instance, command: str, key_path: str | Path, upload: Path | None,
         downloads: Sequence[tuple[str, Path]], boot_timeout: float, say: Callable[[str], None],
         events: EventLog) -> int:
    last: list[str | None] = [None]

    def poll(i: Instance) -> None:
        if i.raw_status != last[0]:
            say(f"  {i.id}: {i.raw_status}")
            last[0] = i.raw_status

    inst = provider.wait_until_usable(inst.id, require_ssh=True, timeout=boot_timeout, on_poll=poll)
    t = SSHTarget.from_instance(inst, key_path)
    say(f"  waiting for ssh {t.user}@{t.host}:{t.port}")
    wait_for_ssh(t, timeout=boot_timeout)
    if upload:
        events.emit("uploading")
        say(f"  uploading {upload} -> {REMOTE_WORKDIR}")
        upload_dir(t, upload)
    else:
        ssh_exec(t, f"mkdir -p {REMOTE_WORKDIR}")
    events.emit("running")
    say(f"  $ {command}")
    t0 = time.monotonic()
    rc = ssh_exec(t, command, cwd=REMOTE_WORKDIR)
    events.emit("exit", rc=rc)
    say(f"  exit {rc} after {time.monotonic() - t0:.1f}s")
    if downloads:
        events.emit("downloading")
    failed: list[str] = []
    for remote, local in downloads:  # one missing file must not cost the others
        say(f"  downloading {remote} -> {local}")
        try:
            download_path(t, remote if remote.startswith("/") else f"{REMOTE_WORKDIR}/{remote}", local)
        except (ProviderError, OSError) as e:
            say(f"  {e}")
            failed.append(remote)
    if failed and rc == 0:
        raise ProviderError(f"download of {', '.join(failed)} failed")
    return rc


def _cleanup(provider: Provider, spec: InstanceSpec, inst: Instance | None, failure: BaseException | None,
             keep: bool, say: Callable[[str], None], events: EventLog) -> None:
    if inst is not None and keep:
        say(f"keeping {inst.id} (remember: podctl destroy {inst.id})")
        return
    try:
        pods = [inst] if inst is not None else _find_lost(provider, spec.name or "", failure)
    except Exception as e:
        events.emit("destroy_failed", id=None, error=f"couldn't check whether the pod was created: {e}")
        say(f"!! pod {spec.name} may exist and be billing, and looking it up failed: {e}\n"
            f"!! check `podctl ls` for that name and `podctl destroy` it")
        return  # the create error is the one to report
    for pod in pods:
        events.emit("destroying", id=pod.id)
        try:
            provider.destroy_instance(pod.id)
        except NotFound:
            pass  # already gone is what we wanted
        except Exception as e:
            events.emit("destroy_failed", id=pod.id, error=str(e))
            say(f"!! FAILED to destroy {pod.id}: {e}\n!! it is still billing; run: podctl destroy {pod.id}")
            raise
        events.emit("destroyed", id=pod.id)
        say(f"destroyed {pod.id}")

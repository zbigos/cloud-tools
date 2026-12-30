"""Folders to and from a pod: tar through ssh, so that a pod needs nothing but tar.

After a dropped connection a transfer starts over. A download arrives in a folder called
``<name>.partial-…`` first, and is moved into place once it is complete.
"""

from __future__ import annotations

import os
import shlex
import shutil
import stat
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path

from .link import Link, check, last_line, read_back
from .providers.base import ProviderError


def upload_dir(link: Link, local: Path, remote: str) -> None:
    """Copy the contents of a local folder into ``remote``. Raises FileNotFoundError if there is
    no such folder, and ProviderError if it can't be read or written."""
    local = Path(local).expanduser()
    if not local.is_dir():
        raise FileNotFoundError(local)
    link.keep_trying(lambda: _send(link, local, remote))


def _send(link: Link, local: Path, remote: str) -> None:
    line = f"mkdir -p {shlex.quote(remote)} && tar xzf - -C {shlex.quote(remote)}"
    with tempfile.TemporaryFile() as errors:
        tar = subprocess.Popen(["tar", "czf", "-", "-C", str(local), "."], stdout=subprocess.PIPE)
        try:
            ssh = subprocess.run(link.ssh(line), stdin=tar.stdout, stderr=errors)
        finally:
            assert tar.stdout is not None
            tar.stdout.close()  # if ssh is gone, tar notices now
            packed = tar.wait()
        text = read_back(errors)
    check(ssh.returncode, text)
    if ssh.returncode != 0 or packed != 0:
        raise ProviderError(f"upload of {local} failed: {last_line(text)}".rstrip(": "))


def download_path(link: Link, remote: str, local: Path) -> None:
    """Copy a remote file or folder into the local folder ``local``, under its own name.

    Files that are there already are replaced, others stay. Raises ProviderError if something is
    missing or can't be unpacked. What did arrive is then still in the ``.partial-…`` folder.
    """
    local = Path(local).expanduser()
    local.mkdir(parents=True, exist_ok=True)
    folder, _, name = remote.rstrip("/").rpartition("/")
    folder = folder or ("/" if remote.startswith("/") else ".")
    stage = Path(tempfile.mkdtemp(prefix=f"{name.strip('.') or 'download'}.partial-", dir=local))
    try:
        link.keep_trying(lambda: _fetch(link, folder, name, stage))
        for item in sorted(stage.iterdir()):
            _move(item, local / item.name)
    except (ProviderError, OSError) as e:
        note = f" (incomplete: {stage})" if any(stage.iterdir()) else ""
        raise ProviderError(f"download of {remote} failed: {e}{note}") from e
    finally:
        if not any(stage.iterdir()):
            stage.rmdir()


def _fetch(link: Link, folder: str, name: str, stage: Path) -> None:
    """One attempt. The bytes go through us, to tell a lost connection from a full local disk."""
    for old in stage.iterdir():
        _remove(old)
    # GNU tar ends with 1 if a file changed while it was read, such as a log. The rest is fine then.
    line = (f"tar czf - -C {shlex.quote(folder)} {shlex.quote(name)}; rc=$?; "
            f"if [ $rc -eq 1 ] && tar --version 2>/dev/null | grep -q GNU; then rc=0; fi; exit $rc")
    with tempfile.TemporaryFile() as ssh_errors, tempfile.TemporaryFile() as tar_errors:
        ssh = subprocess.Popen(link.ssh(line), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=ssh_errors)
        tar = subprocess.Popen(["tar", "xzf", "-", "-C", str(stage)], stdin=subprocess.PIPE, stderr=tar_errors)
        assert ssh.stdout is not None and tar.stdin is not None
        try:
            with suppress(BrokenPipeError):  # tar gave up; its exit code says why
                shutil.copyfileobj(ssh.stdout, tar.stdin, 1 << 16)
                rc, text = ssh.wait(), read_back(ssh_errors)
                check(rc, text)
                if rc != 0:
                    raise ProviderError(last_line(text) or f"tar on the pod ended with {rc}")
                if "file changed as we read it" in text:
                    link.say(f"  warning: {last_line(text)}")
                tar.stdin.close()
            if tar.wait() != 0:
                raise ProviderError(last_line(read_back(tar_errors)) or "can't unpack it here")
        finally:
            for process in (ssh, tar):
                process.kill()
                process.wait()
            ssh.stdout.close()
            with suppress(BrokenPipeError):
                tar.stdin.close()
            stage.chmod(0o700)  # the archive may have set it, if it holds "."


def _writable(folder: Path) -> int:
    """Make sure that entries can be moved out of a folder. Returns the mode it had."""
    mode = stat.S_IMODE(folder.lstat().st_mode)
    folder.chmod(mode | stat.S_IRWXU)
    return mode


def _is_folder(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


def _move(source: Path, target: Path) -> None:
    """Rename, or merge into a folder that is there already. Never follows a symlink."""
    if not _is_folder(source):
        os.replace(source, target)
        return
    mode = _writable(source)
    if _is_folder(target):
        _writable(target)
        for item in sorted(source.iterdir()):
            _move(item, target / item.name)
        source.rmdir()
    else:
        if target.is_symlink() or target.exists():
            target.unlink()
        os.replace(source, target)
    target.chmod(mode)


def _remove(path: Path) -> None:
    """Delete what an earlier attempt left, read-only folders included."""
    if not _is_folder(path):
        path.unlink()
        return
    _writable(path)
    for folder, names, _ in os.walk(path):
        for name in names:
            if _is_folder(Path(folder, name)):
                _writable(Path(folder, name))
    shutil.rmtree(path)

"""Paths chosen by an agent, a pod or a web form, handled safely.

Two rules, used by everything that touches a workspace from the host side:

- a relative path is resolved *with its symlinks* and must still be inside its
  root (:func:`resolve_inside`);
- a copy takes regular files only and follows no symlink, on either side
  (:func:`safe_copy_tree`). An agent can run commands while the host copies
  into its workspace, so checking a path first and opening it later is not
  enough: every directory is opened relative to its parent with ``O_NOFOLLOW``.
"""

from __future__ import annotations

import os
import posixpath
import shutil
import stat
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from fnmatch import fnmatchcase
from pathlib import Path

# Where the sandbox mounts an agent's workspace (see agent/sandbox.py).
GUEST_ROOT = "/workspace"

# Deeper than any real project, shallow enough for the stack and the fd limit.
MAX_DEPTH = 64

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
# O_NONBLOCK: opening a FIFO that replaced a file must not hang the daemon.
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC


def resolve_inside(root: Path | str, rel: object) -> Path:
    """The real path of ``root/rel``; ``ValueError`` unless it is inside ``root``."""
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("path must be a non-empty string")
    if Path(rel).is_absolute():
        raise ValueError(f"path must be relative, got {rel!r}")
    real_root = Path(root).resolve()
    try:
        target = (real_root / rel).resolve()
    except (OSError, RuntimeError) as e:  # e.g. a symlink loop
        raise ValueError(f"cannot resolve {rel!r}: {e}") from None
    if not target.is_relative_to(real_root):
        raise ValueError(f"path escapes its directory: {rel!r}")
    return target


def guest_relative(path: object) -> str:
    """A path as an agent writes it, relative to its workspace and tidied up.

    The sandbox mounts the workspace at ``/workspace``, so an agent may use
    that prefix: ``/workspace/out/a.json``, ``./out/a.json`` and ``out/a.json``
    are the same file. Other absolute paths are a ``ValueError``. The result
    can still lead outside with ``..``; :func:`resolve_guest` checks that.
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a non-empty string")
    tidy = posixpath.normpath(path)
    if tidy == GUEST_ROOT or tidy.startswith(GUEST_ROOT + "/"):
        return tidy[len(GUEST_ROOT) + 1:] or "."
    if tidy.startswith("/"):
        raise ValueError(f"path must be relative to {GUEST_ROOT}, got {path!r}")
    return tidy


def resolve_guest(workspace: Path | str, path: object) -> tuple[Path, str]:
    """The real path of a file an agent names, and its one true name.

    The name is relative to the workspace with symlinks resolved, so two names
    are equal exactly when they mean the same file. ``ValueError`` as in
    :func:`resolve_inside`.
    """
    target = resolve_inside(workspace, guest_relative(path))
    return target, str(target.relative_to(Path(workspace).resolve()))


def is_plain_name(name: str) -> bool:
    """True for a single path component: no separators, not ``.`` or ``..``."""
    return bool(name) and name not in (".", "..") and "/" not in name and "\0" not in name


def find_escaping_link(root: Path | str) -> str | None:
    """The first symlink under ``root`` that leads outside it, if there is one.

    For host-side tools that open files by themselves inside a workspace.
    """
    real_root = Path(root).resolve()
    for folder, dirs, files in os.walk(real_root):  # os.walk does not follow links
        for name in (*dirs, *files):
            path = Path(folder, name)
            if path.is_symlink():
                rel = str(path.relative_to(real_root))
                try:
                    resolve_inside(real_root, rel)
                except ValueError:
                    return rel
    return None


def safe_copy_tree(src: Path | str, root: Path | str, rel: str = ".", *,
                   skip: Iterable[str] = ()) -> list[str]:
    """Copy ``src`` (a directory, or one regular file) to ``root/rel``.

    ``root`` is trusted; nothing below it is. Missing directories are created,
    existing files are replaced atomically, and a symlink where a directory
    should be is an ``OSError``. ``skip`` holds glob patterns matched against
    paths relative to ``src``. Returns the entries that were left out because
    they are symlinks, devices, sockets or FIFOs, or nested too deep.
    """
    if Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError(f"path must stay inside its directory: {rel!r}")
    src, parts = Path(src), Path(rel).parts
    skipped: list[str] = []
    mode = src.lstat().st_mode
    if stat.S_ISREG(mode) and parts:
        with _open_fd(src.parent, os.O_RDONLY | os.O_DIRECTORY) as src_fd, \
                _open_below(Path(root), parts[:-1]) as dst_fd:
            if not _copy_file(src_fd, src.name, dst_fd, parts[-1]):
                skipped.append(src.name)
    elif stat.S_ISDIR(mode):
        with _open_fd(src, _DIR_FLAGS) as src_fd, _open_below(Path(root), parts) as dst_fd:
            _copy_dir(src_fd, dst_fd, (), tuple(skip), skipped)
    else:
        raise ValueError(f"not a regular file or directory: {src.name!r}")
    return skipped


@contextmanager
def _open_fd(path: Path | str, flags: int, dir_fd: int | None = None) -> Iterator[int]:
    fd = os.open(path, flags, dir_fd=dir_fd)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _open_below(root: Path, parts: tuple[str, ...]) -> Iterator[int]:
    """Open ``root/parts`` one component at a time, creating what is missing."""
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in parts:
            child = _make_dir(fd, part)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _make_dir(parent_fd: int, name: str) -> int:
    try:
        os.mkdir(name, 0o755, dir_fd=parent_fd)
    except FileExistsError:
        pass
    return os.open(name, _DIR_FLAGS, dir_fd=parent_fd)  # a symlink fails here


def _copy_dir(src_fd: int, dst_fd: int, prefix: tuple[str, ...],
              skip: tuple[str, ...], skipped: list[str]) -> None:
    for name in sorted(os.listdir(src_fd)):
        path = (*prefix, name)
        rel = "/".join(path)
        if any(fnmatchcase(rel, pattern) for pattern in skip):
            continue
        mode = os.stat(name, dir_fd=src_fd, follow_symlinks=False).st_mode
        if stat.S_ISDIR(mode) and len(path) < MAX_DEPTH:
            with _open_fd(name, _DIR_FLAGS, src_fd) as sub_src:
                sub_dst = _make_dir(dst_fd, name)
                try:
                    _copy_dir(sub_src, sub_dst, path, skip, skipped)
                finally:
                    os.close(sub_dst)
        elif not stat.S_ISREG(mode) or not _copy_file(src_fd, name, dst_fd, name):
            skipped.append(rel)


def _copy_file(src_fd: int, src_name: str, dst_fd: int, dst_name: str) -> bool:
    """Copy one regular file; False if it turned into something else.

    The data goes to a new file that is renamed into place, so a symlink at
    the destination is replaced, never written through, and nobody sees a
    half-copied file.
    """
    with _open_fd(src_name, _READ_FLAGS, src_fd) as fd:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return False
        temp = f".copy-{uuid.uuid4().hex}"
        out_fd = os.open(temp, _CREATE_FLAGS, 0o600, dir_fd=dst_fd)
        try:
            with open(out_fd, "wb") as out, open(fd, "rb", closefd=False) as source:
                shutil.copyfileobj(source, out, 1024 * 1024)
                out.flush()
                os.fchmod(out_fd, info.st_mode & 0o777)
                os.utime(out_fd, ns=(info.st_atime_ns, info.st_mtime_ns))
            os.replace(temp, dst_name, src_dir_fd=dst_fd, dst_dir_fd=dst_fd)
        except BaseException:
            try:
                os.unlink(temp, dir_fd=dst_fd)
            except FileNotFoundError:
                pass
            raise
    return True

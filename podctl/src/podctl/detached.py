"""Runs a command on a pod so that it survives a dropped SSH connection.

``scripts/run-start.sh`` starts it, detached, with its output in a file and its exit code in
another. ``scripts/run-follow.sh`` sends that output, from the byte where the last connection ended.
"""

from __future__ import annotations

import os
import re
import secrets
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from typing import IO

from .link import Dropped, Link, PodLost, check, last_line, read_back
from .pod_scripts import script
from .providers.base import ProviderError

_GONE, _WIPED = 3, 4  # exit codes of the scripts
_MAX_ODD_ENDS = 10  # how often following may fail for no known reason, such as a pod out of memory


class CommandGone(ProviderError):
    """The command isn't running any more and left no exit code. The pod can still be reached."""


def run_detached(link: Link, command: str, cwd: str) -> int:
    """Run a shell line in ``cwd`` on the pod, copying its output to our stdout. Returns its exit code.

    Raises :class:`CommandGone` if there is none, and :class:`~podctl.link.PodLost` if the pod is.
    """
    run = _Run(link, cwd)
    link.keep_trying(lambda: run.prepare(command))
    link.keep_trying(run.start)
    return link.keep_trying(run.follow)


def _remote(name: str, *args: str) -> str:
    """The shell line that runs one of our scripts on the pod."""
    return f"exec sh -c {shlex.quote(script(name))} podctl {shlex.join(args)}"


def _write_out(data: bytes) -> None:
    """To the same place where ssh would print: file descriptor 1, not ``sys.stdout``."""
    view = memoryview(data)
    while view:
        view = view[os.write(1, view):]


class _Run:
    """One command. Each step can be repeated without running it a second time."""

    def __init__(self, link: Link, cwd: str) -> None:
        self._link = link
        self._cwd = cwd
        self._id = f"run-{secrets.token_hex(8)}"
        self._received = 0  # bytes of output that were passed on
        self._odd_ends = 0

    def prepare(self, command: str) -> None:
        """Put the command into the run's folder. As an argument of the start script it would
        show up in the process list, where the command's own ``pkill -f`` could hit the script."""
        folder = f'"$HOME"/.podctl/{self._id}'
        self._link.call(f"mkdir -p {shlex.quote(self._cwd)} {folder} && "
                        f"printf %s {shlex.quote(command)} >{folder}/command.new && "
                        f"mv {folder}/command.new {folder}/command")

    def start(self) -> None:
        """Returns once the command runs. The remote script stays; only our connection to it ends."""
        with self._ssh(_remote("run-start.sh", self._id, self._cwd)) as (ssh, errors):
            if self._found_id(ssh):
                return
            rc = ssh.wait()
            self._check(rc, read_back(errors))
            raise ProviderError(f"could not start the command: {last_line(read_back(errors)) or rc}")

    def follow(self) -> int:
        """Pass on the output from where we are until the command ends."""
        with self._ssh(_remote("run-follow.sh", self._id, str(self._received))) as (ssh, errors):
            if self._found_id(ssh):
                self._link.up()
            assert ssh.stdout is not None
            while data := ssh.stdout.read(1 << 16):
                _write_out(data)
                self._received += len(data)
            rc = ssh.wait()
            text = read_back(errors)
        self._check(rc, text)
        if rc == 0 and (code := re.search(rf"^{self._id} exit (\d+)$", text, re.MULTILINE)):
            return int(code[1])
        reason = last_line(text) or f"it ended with {rc}"
        self._odd_ends += 1
        if self._odd_ends > _MAX_ODD_ENDS:
            raise ProviderError(f"can't follow the command's output: {reason}")
        raise Dropped(reason)

    def _check(self, rc: int, errors: str) -> None:
        check(rc, errors)
        if rc == _WIPED:
            raise PodLost("the pod was restarted, and the command is gone")
        if rc == _GONE:
            raise CommandGone("the command is gone without an exit code: the pod was restarted, its disk is "
                              "full, or something killed all processes")

    def _found_id(self, ssh: subprocess.Popen[bytes]) -> bool:
        """Read up to the line with our id. Before it, a ``.bashrc`` may have printed something."""
        assert ssh.stdout is not None
        return any(line.strip() == self._id.encode() for line in iter(ssh.stdout.readline, b""))

    @contextmanager
    def _ssh(self, line: str) -> Iterator[tuple[subprocess.Popen[bytes], IO[bytes]]]:
        """ssh with its stdout as an unbuffered pipe and its stderr in a file. Ends with the block."""
        sys.stdout.flush()
        with tempfile.TemporaryFile() as errors:
            ssh = subprocess.Popen(self._link.ssh(line), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=errors, bufsize=0)
            try:
                yield ssh, errors
            finally:
                ssh.kill()
                ssh.wait()
                assert ssh.stdout is not None
                ssh.stdout.close()

"""``podctl ssh``, ``exec`` and ``run``: commands on an instance."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path
from typing import Any

import click

from .. import ssh, workload
from ..events import EventLog, record
from .common import Ctx, _key_paths, _target
from .money import _guard_cost
from .pod_options import _build_spec, _spec_options


def _shell_line(command: tuple[str, ...]) -> str:
    """One argument is a shell line; several are quoted, so that they arrive as given."""
    return command[0] if len(command) == 1 else shlex.join(command)


@click.command(name="ssh")
@click.argument("instance_id")
@click.option("--ssh-key", type=click.Path(path_type=Path))
@click.pass_obj
def ssh_cmd(o: Ctx, instance_id: str, ssh_key: Path | None) -> None:
    """Interactive shell on an instance."""
    sys.exit(ssh.ssh_interactive(_target(o, instance_id, ssh_key)))


@click.command(name="exec", context_settings={"ignore_unknown_options": True})
@click.argument("instance_id")
@click.argument("command", nargs=-1, required=True, type=click.UNPROCESSED)
@click.option("--ssh-key", type=click.Path(path_type=Path))
@click.option("--cwd")
@click.pass_obj
def exec_cmd(o: Ctx, instance_id: str, command: tuple[str, ...], ssh_key: Path | None, cwd: str | None) -> None:
    """Run a command on an existing instance.

    \b
        podctl exec ID -- nproc                      # arguments arrive exactly as given
        podctl exec ID -- 'nproc && free -g | head'  # one argument is a shell line
    """
    t = _target(o, instance_id, ssh_key)
    sys.exit(ssh.ssh_exec(t, _shell_line(command), cwd=cwd))


@click.command(context_settings={"ignore_unknown_options": True})
@_spec_options
@click.option("--upload", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Local dir copied to /workspace/job before running.")
@click.option("--download", "downloads", nargs=2, type=(str, click.Path(path_type=Path)), metavar="REMOTE LOCAL",
              multiple=True, help="Fetch REMOTE (relative to /workspace/job) into LOCAL dir afterwards. Repeatable.")
@click.option("--keep", is_flag=True, help="Don't destroy the instance afterwards.")
@click.option("--events", "events_path", type=click.Path(dir_okay=False, path_type=Path),
              help="Append progress as JSON lines to this file (for programs; see the README).")
@click.argument("command", nargs=-1, required=True, type=click.UNPROCESSED)
@click.pass_obj
def run(o: Ctx, command: tuple[str, ...], upload: Path | None, downloads: tuple[tuple[str, Path], ...], keep: bool,
        yes: bool, allow_unknown_price: bool, events_path: Path | None, **kw: Any) -> None:
    """One-shot: create, run COMMAND over ssh, (fetch results), destroy.

    \b
        podctl run --shape cpu3c-2 -- python3 -c "print(1, 2)"  # arguments arrive exactly as given
        podctl run --shape cpu3c-2 -- 'nproc && free -g'        # one argument is a shell line
    """
    def body(events: EventLog) -> int:
        priv, _ = _key_paths(o, kw.get("ssh_key"))
        if kw.get("max_runtime") is None:
            kw["max_runtime"] = "2h"  # dead-man's switch if this process dies before cleanup
        spec = _build_spec(o, **kw)
        _guard_cost(o, spec, yes, "run on", allow_unknown=allow_unknown_price)
        return workload.run(o.provider, spec, _shell_line(command), key_path=priv, upload=upload, downloads=downloads,
                            keep=keep, say=lambda m: click.echo(m, err=True), events=events)

    sys.exit(record(events_path, body))

"""``podctl model tunnel``."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import click

from . import serve
from .ssh_forward import open_tunnel
from .workload import SSHTarget

if TYPE_CHECKING:
    from .cli import Ctx


def _say(message: str) -> None:
    click.echo(message, err=True)


def register(group: click.Group, key_paths: Callable[[Ctx, Path | None], tuple[Path, Path]]) -> None:
    """Add the command to the ``model`` group. ``cli`` passes its key lookup in,
    since importing ``cli`` from here would be circular."""

    @group.command("tunnel")
    @click.argument("instance_id")
    @click.option("--local-port", default=8000, show_default=True)
    @click.option("--no-log", is_flag=True, help="Don't log requests / token usage to stderr.")
    @click.pass_obj
    def model_tunnel(o: Ctx, instance_id: str, local_port: int, no_log: bool) -> None:
        """Forward localhost:PORT to the pod's API via a logging proxy (Ctrl-C to close).

        The SSH forward lands on a throwaway local port and a local proxy sits in
        front of it on --local-port, logging each request's latest message
        and, after the response, its reasoning/output token counts and tok/s.
        A dropped SSH connection is restarted; requests wait up to 10 s for it.
        """
        target = SSHTarget.from_instance(o.provider.get_instance(instance_id), key_paths(o, None)[0])
        info = serve.recall(instance_id)
        with open_tunnel(target, serve.PORT, local_port=local_port, say=_say, log_requests=not no_log):
            _say(f"http://localhost:{local_port}/v1  model={info.get('served_name', '?')}"
                 + ("  (needs the api key: podctl model info)" if info.get("api_key") else ""))
            try:
                threading.Event().wait()
            except KeyboardInterrupt:
                pass

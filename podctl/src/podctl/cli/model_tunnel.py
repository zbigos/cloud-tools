"""``podctl model tunnel``, and ``podctl model claude``, which runs Claude Code through one."""

from __future__ import annotations

import os
import shutil
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import IO, Any

import click

from ..models import Instance
from ..serving import boot, claude_code
from ..serving.pod_spec import PORT
from ..serving.server_info import ServerFacts, preflight, server_facts
from ..ssh import SSHTarget
from ..state import recall
from ..tunnel.ssh_forward import open_tunnel
from .common import Ctx, _key_paths

LOG_DIR = Path("~/.cache/podctl/logs").expanduser()


def _say(message: str) -> None:
    click.echo(message, err=True)


def _warn(message: str) -> None:
    click.secho(f"warning: {message}", fg="yellow", err=True)


def _find_claude() -> str:
    """Path of the ``claude`` command. Raises click.ClickException if it is not installed."""
    if path := shutil.which("claude"):
        return path
    raise click.ClickException(f"`claude` is not on your PATH. Install Claude Code first: {claude_code.INSTALL_DOCS}")


def _require_ready(target: SSHTarget) -> None:
    """Raises click.ClickException unless the model server on the pod is up."""
    phase = boot.phase(target)
    if phase != "ready":
        raise click.ClickException(f"{target.instance_id} is not ready (phase: {phase}). "
                                   f"See: podctl model status {target.instance_id}")


def _settings(port: int, info: dict[str, Any], facts: ServerFacts, context: int | None,
              max_output: int | None) -> dict[str, str]:
    """Flags first, then what the server says, then what `model up` recorded. The
    server knows better: llama.cpp caps a slot to the model's trained context."""
    model = info.get("served_name") or facts.served_name
    if not model:
        raise click.ClickException("couldn't find out which model the pod serves")
    context = context or facts.context
    if not context and (context := info.get("context")):
        _warn(f"the server didn't report its context size; using the configured {context} tokens")
    if not context:
        _warn("neither the server nor `model up` knows the context size of this pod")
        raise click.UsageError("pass --context TOKENS, the most one request may use")
    return claude_code.claude_settings(port, model, api_key=info.get("api_key"), context=context,
                                       max_output=max_output)


@contextmanager
def _request_log(instance_id: str) -> Iterator[tuple[IO[str], Callable[[str], None]]]:
    """A log file instead of stderr, which would garble Claude Code's screen.
    0600: it shows the beginning of every prompt."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"claude-{instance_id}-{datetime.now():%Y%m%d-%H%M%S}.log"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8", buffering=1) as f:

        def log(message: str) -> None:
            f.write(f"{datetime.now():%H:%M:%S} {message}\n")

        _say(f"request log: {path}")
        yield f, log


def _print_env(target: SSHTarget, info: dict[str, Any], *, port: int, context: int | None,
               max_output: int | None) -> None:
    """``--print-env``: exports to stdout. Opens a short-lived tunnel only if something must be asked."""
    facts = ServerFacts()
    if not (context and info.get("served_name")):  # otherwise there is nothing to ask the pod
        _require_ready(target)
        with open_tunnel(target, PORT, say=_say, log_requests=False) as temporary:
            facts = server_facts(temporary, info.get("api_key"))
    click.echo(claude_code.export_lines(_settings(port, info, facts, context, max_output)))
    _say(f"# in another terminal: podctl model tunnel {target.instance_id} --local-port {port}")


def _run(claude: str, args: tuple[str, ...], target: SSHTarget, info: dict[str, Any], *, local_port: int,
         context: int | None, max_output: int | None) -> int:
    """Open the tunnel, send a test request, run claude. Returns its exit code."""
    api_key = info.get("api_key")
    with _request_log(target.instance_id) as (log_file, log), \
            open_tunnel(target, PORT, local_port=local_port, say=log, ssh_stderr=log_file) as port:
        settings = _settings(port, info, server_facts(port, api_key), context, max_output)
        model = settings["ANTHROPIC_MODEL"]
        _say(f"checking {model} on http://127.0.0.1:{port} ...")
        preflight(port, model, api_key)
        _say(f"starting claude with {model}, {settings['CLAUDE_CODE_MAX_CONTEXT_TOKENS']} tokens of context, "
             f"replies up to {settings['CLAUDE_CODE_MAX_OUTPUT_TOKENS']}")
        return claude_code.run_claude(claude, args, settings)


def _still_running(inst: Instance) -> str:
    """The reminder printed when claude exits: price, auto-stop, and the destroy command."""
    price = "an unknown price" if inst.cost_per_hr is None else f"${inst.cost_per_hr:.3f}/hr"
    stop = f"auto-stop at {inst.stop_at.astimezone():%Y-%m-%d %H:%M}" if inst.stop_at else "no auto-stop"
    return (f"\npod {inst.id} is still running at {price} ({stop}). When you are done with it:\n"
            f"  podctl destroy {inst.id}")


@click.command("tunnel")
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
    target = SSHTarget.from_instance(o.provider.get_instance(instance_id), _key_paths(o, None)[0])
    info = recall(instance_id)
    with open_tunnel(target, PORT, local_port=local_port, say=_say, log_requests=not no_log):
        _say(f"http://localhost:{local_port}/v1  model={info.get('served_name', '?')}"
             + ("  (needs the api key: podctl model info)" if info.get("api_key") else ""))
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass


@click.command("claude")
@click.argument("instance_id")
@click.argument("claude_args", nargs=-1, type=click.UNPROCESSED)
@click.option("--local-port", type=click.IntRange(1, 65535),
              help="Local port of the tunnel. Default: a free one (8000 with --print-env).")
@click.option("--context", type=click.IntRange(min=1), help="Context size in tokens. Default: ask the server.")
@click.option("--max-output", type=click.IntRange(min=1),
              help="Longest reply in tokens. Default: an eighth of the context, between 4096 and 32000.")
@click.option("--print-env", is_flag=True,
              help="Only print the exports, for a `claude` you start yourself next to `podctl model tunnel`.")
@click.option("--ssh-key", type=click.Path(path_type=Path))
@click.pass_obj
def model_claude(o: Ctx, instance_id: str, claude_args: tuple[str, ...], local_port: int | None,
                 context: int | None, max_output: int | None, print_env: bool, ssh_key: Path | None) -> None:
    """Run Claude Code against the pod's model, through a tunnel.

    \b
        podctl model claude ID
        podctl model claude ID -- -p "fix the tests"   # after --: arguments for claude
        eval "$(podctl model claude ID --print-env)"   # with `podctl model tunnel ID` elsewhere
    """
    claude = "" if print_env else _find_claude()
    inst = o.provider.get_instance(instance_id)
    target = SSHTarget.from_instance(inst, _key_paths(o, ssh_key)[0])
    info = recall(instance_id)
    if print_env:
        _print_env(target, info, port=local_port or PORT, context=context, max_output=max_output)
        return
    if any(a == "--settings" or a.startswith("--settings=") for a in claude_args):
        _warn("your --settings replaces the file podctl passes; an `env` block in your settings can now win")
    _require_ready(target)
    try:
        code = _run(claude, claude_args, target, info, local_port=local_port or 0, context=context,
                    max_output=max_output)
    finally:
        _say(_still_running(inst))
    sys.exit(code)

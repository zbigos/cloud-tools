"""The root command: global options, error messages, and the list of all commands."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import click

from .. import __version__
from ..config import ConfigError
from ..credentials import CredentialError
from ..providers.base import ProviderError
from . import catalog, instances, money, remote
from .common import Ctx
from .creds import creds
from .model import model


class PodctlGroup(click.Group):
    """Turns library errors into clean one-line messages instead of tracebacks."""

    def invoke(self, ctx: click.Context) -> Any:
        """Print a known library error and exit with 2. With ``-vv`` the traceback comes through."""
        try:
            return super().invoke(ctx)
        except (ConfigError, CredentialError, ProviderError, KeyError, TimeoutError, NotImplementedError) as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                raise
            click.secho(f"error: {e}", fg="red", err=True)
            sys.exit(2)


@click.group(cls=PodctlGroup)
@click.option("-p", "--provider", envvar="PODCTL_PROVIDER", help="Provider (default from config, else runpod).")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output.")
@click.option("--config", "config_path", type=click.Path(path_type=Path), help="Config file path.")
@click.option("-v", "--verbose", count=True)
@click.version_option(__version__)
@click.pass_context
def main(ctx: click.Context, provider: str | None, as_json: bool, config_path: Path | None, verbose: int) -> None:
    """Rent and drive cloud compute from one CLI."""
    logging.basicConfig(level=[logging.WARNING, logging.INFO, logging.DEBUG][min(verbose, 2)], format="%(message)s")
    ctx.obj = Ctx(provider, as_json, config_path)


for command in (
    catalog.shapes, catalog.volumes, catalog.providers,
    instances.ls, instances.show, instances.create, instances.destroy, instances.stop, instances.start,
    remote.ssh_cmd, remote.exec_cmd, remote.run,
    money.balance, money.price, money.extend,
    model, creds,
):
    main.add_command(command)

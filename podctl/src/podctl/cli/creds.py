"""``podctl creds``: where API keys come from, and storing them in the OS keyring."""

from __future__ import annotations

import getpass

import click

from ..credentials import KeyringSource, Scope
from .common import Ctx


@click.group()
def creds() -> None:
    """Inspect and store API keys (values are never printed)."""


@creds.command("status")
@click.pass_obj
def creds_status(o: Ctx) -> None:
    """Where each scope's key would come from."""
    res = o.cfg.resolver()
    click.echo(f"provider: {o.provider_name}   sources (in order): {', '.join(o.cfg.credential_sources)}")
    for r in res.status(o.provider_name):
        where = r.secret.source if r.secret else ("MISSING" + (f" ({r.note})" if r.note else ""))
        click.echo(f"  {r.scope.value:<5}  {where}")
    if not any(r.secret for r in res.status(o.provider_name) if r.scope is Scope.READ):
        click.echo("  (read calls fall back to the write key if present)")


@creds.command("set")
@click.argument("provider")
@click.option("--scope", type=click.Choice([s.value for s in Scope]), required=True)
def creds_set(provider: str, scope: str) -> None:
    """Store a key in the OS keyring (prompted, not echoed, not in shell history)."""
    value = getpass.getpass(f"{provider} {scope} key: ")
    if not value.strip():
        raise click.ClickException("empty key")
    KeyringSource().set(provider, Scope(scope), value)
    click.echo(f"stored in keyring as podctl/{provider}:{scope}")


@creds.command("delete")
@click.argument("provider")
@click.option("--scope", type=click.Choice([s.value for s in Scope]), required=True)
def creds_delete(provider: str, scope: str) -> None:  # noqa: D103 - a docstring would change the help text
    KeyringSource().delete(provider, Scope(scope))
    click.echo("deleted")

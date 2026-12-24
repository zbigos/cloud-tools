"""What the CLI modules share: the context object, formatting and parsing."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import click

from ..config import Config
from ..models import to_jsonable
from ..providers import get_provider_class
from ..providers.base import Provider
from ..ssh import SSHTarget


class Ctx:
    def __init__(self, provider_name: str | None, as_json: bool, config_path: Path | None) -> None:
        self.cfg = Config.load(config_path)
        self.provider_name = provider_name or self.cfg.default_provider
        self.as_json = as_json
        self._provider: Provider | None = None

    @property
    def provider(self) -> Provider:
        if self._provider is None:
            cls = get_provider_class(self.provider_name)
            self._provider = cls(self.cfg.resolver(), self.cfg.provider_settings(self.provider_name))
        return self._provider

    def setting(self, key: str, default: Any = None) -> Any:
        return self.cfg.provider_settings(self.provider_name).get(key, default)

    def emit(self, obj: Any, table: Callable[[], object] | None = None) -> None:
        if self.as_json:
            click.echo(json.dumps(to_jsonable(obj), indent=2))
        elif table:
            table()


def _fmt_money(v: Decimal | None, places: int = 3) -> str:
    return "-" if v is None else f"${Decimal(v):.{places}f}"


def _table(rows: list[list[Any]], headers: list[str]) -> None:
    rows = [[("" if c is None else str(c)) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    click.echo("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    for r in rows:
        click.echo("  ".join(c.ljust(w) for c, w in zip(r, widths)))


def _fmt_stop(at: datetime | None, short: bool = False) -> str:
    """Auto-stop time in local time plus how far away it is."""
    if at is None:
        return "-" if short else "never"
    left = (at - datetime.now(timezone.utc)).total_seconds()
    rel = "overdue" if left < 0 else (f"{left / 3600:.1f}h" if left >= 3600 else f"{left / 60:.0f}m")
    local = at.astimezone()
    return f"{local:%H:%M} ({rel})" if short else f"{local:%Y-%m-%d %H:%M %Z} (in {rel})"


def _duration(s: str | None) -> int | None:
    if s is None or s.lower() in ("0", "", "none", "never", "off"):
        return None
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    try:
        return int(float(s[:-1]) * mult[s[-1]]) if s[-1] in mult else int(s)
    except (ValueError, KeyError):
        raise click.BadParameter(f"bad duration {s!r}; use e.g. 90s, 30m, 2h") from None


def _parse_iso(v: object) -> datetime | None:
    if not v:
        return None
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None


def _key_paths(o: Ctx, ssh_key: Path | None) -> tuple[Path, Path]:
    priv = Path(ssh_key or o.setting("ssh_private_key", "~/.ssh/id_ed25519")).expanduser()
    pub = Path(o.setting("ssh_public_key", f"{priv}.pub")).expanduser() if not ssh_key else Path(f"{priv}.pub")
    if not pub.exists():
        raise click.ClickException(f"no SSH public key at {pub}; generate with: ssh-keygen -t ed25519")
    return priv, pub


def _target(o: Ctx, instance_id: str, ssh_key: Path | None = None) -> SSHTarget:
    priv, _ = _key_paths(o, ssh_key)
    return SSHTarget.from_instance(o.provider.get_instance(instance_id), priv)

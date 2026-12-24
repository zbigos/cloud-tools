"""``podctl shapes``, ``volumes`` and ``providers``: what there is to rent, and from whom."""

from __future__ import annotations

from decimal import Decimal

import click

from ..models import Kind
from ..providers import available
from .common import Ctx, _fmt_money, _table


@click.command()
@click.option("--kind", type=click.Choice(["cpu", "gpu"]), help="Only CPU or GPU shapes.")
@click.option("--available/--all", "only_available", default=True, show_default=True)
@click.option("--max-price", type=float, help="Max on-demand $/hr.")
@click.pass_obj
def shapes(o: Ctx, kind: str | None, only_available: bool, max_price: float | None) -> None:
    """List capacity shapes and prices."""
    res = o.provider.list_shapes(Kind(kind) if kind else None)
    if only_available:
        res = [s for s in res if s.available is not False]
    if max_price is not None:
        res = [s for s in res if s.price_per_hr is not None and s.price_per_hr <= Decimal(str(max_price))]
    res.sort(key=lambda s: (s.kind.value, s.price_per_hr if s.price_per_hr is not None else Decimal(1e9)))
    o.emit(res, lambda: _table(
        [[s.id, s.kind.value, s.name, s.vcpus, s.memory_gb,
          f"{s.gpu_count}x{s.gpu_memory_gb:g}G" if s.gpu_count else "",
          _fmt_money(s.price_per_hr), _fmt_money(s.spot_price_per_hr),
          {True: "yes", False: "no", None: "?"}[s.available]] for s in res],
        ["SHAPE", "KIND", "NAME", "VCPU", "RAM_GB", "GPU", "$/HR", "SPOT", "AVAIL"],
    ))


@click.command()
@click.pass_obj
def volumes(o: Ctx) -> None:
    """List network volumes."""
    lv = getattr(o.provider, "list_volumes", None)
    if lv is None:
        raise click.ClickException(f"{o.provider_name} has no volume support")
    vs = lv()
    o.emit(vs, lambda: _table([[v.get("id"), v.get("name"), v.get("kind"), v.get("size") or "usage",
                                v.get("dataCenter") or "any", v.get("type")] for v in vs],
                              ["ID", "NAME", "KIND", "GB", "DC", "TYPE"]))


@click.command()
def providers() -> None:
    """List installed providers."""
    for name, cls in sorted(available().items()):
        click.echo(f"{name:<10} {cls.__module__}.{cls.__qualname__}")

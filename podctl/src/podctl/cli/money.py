"""The parts of the CLI that decide what a pod may cost and for how long it runs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import click

from .common import Ctx, _duration, _fmt_money, _fmt_stop, _parse_iso
from ..models import Instance, InstanceSpec, Shape, to_jsonable


def _guard_cost(o: Ctx, spec: InstanceSpec, yes: bool, what: str, *, allow_unknown: bool = False,
                max_price: Decimal | None = None) -> None:
    """Show the price, enforce max_cost_per_hr and --max-price, ask before spending money."""
    shape = o.provider.find_shape(spec.shape)
    price = _price_of(shape, spec.spot)
    configured = o.setting("max_cost_per_hr")
    limits = [("max_cost_per_hr (config)", Decimal(str(configured)))] if configured is not None else []
    if max_price is not None:
        limits.append(("--max-price", max_price))
    for name, limit in limits:
        if price is None and not allow_unknown:
            raise click.ClickException(f"can't tell what {spec.shape} costs, so can't check it against {name} "
                                       f"${limit}; pass --allow-unknown-price to go ahead anyway")
        if price is not None and price > limit:
            raise click.ClickException(f"{spec.shape} costs ${price}/hr > {name} ${limit}")
    msg = f"{what} {spec.shape} [{spec.image}] on {o.provider_name} at {_fmt_money(price)}/hr"
    if shape is None:
        msg += "  (shape not in catalogue; price unknown)"
    if spec.max_runtime_s:
        at = datetime.now(timezone.utc) + timedelta(seconds=spec.max_runtime_s)
        msg += f"\n  auto-stop: {_fmt_stop(at)}; stopping wipes everything outside your volume"
    else:
        msg += "\n  auto-stop: never; billed until you `podctl destroy` it"
    if not yes:
        click.confirm(msg + "?", abort=True, err=True)
    else:
        click.echo(msg, err=True)


def _price_of(shape: Shape | None, spot: bool = False) -> Decimal | None:
    """$/hr, or None if the shape or its price is unknown."""
    if shape is None:
        return None
    return shape.spot_price_per_hr if spot else shape.price_per_hr


@contextmanager
def still_billing(instance_id: str) -> Iterator[None]:
    """Whatever goes wrong in here, the last thing said is how to stop paying."""
    tail = f"\n{instance_id} is still running and billing. Stop paying with:\n  podctl destroy {instance_id}"
    try:
        yield
    except click.ClickException as e:
        raise click.ClickException(e.message + tail) from e
    except KeyboardInterrupt:
        raise click.ClickException("interrupted" + tail) from None
    except Exception as e:
        raise click.ClickException((str(e) or type(e).__name__) + tail) from e


@click.command()
@click.argument("shape")
@click.pass_obj
def price(o: Ctx, shape: str) -> None:
    """What SHAPE costs per hour, e.g. cpu3c-8 or "gpu:NVIDIA A40:2"."""
    found = o.provider.find_shape(shape)
    on_demand, spot = _price_of(found), _price_of(found, spot=True)
    o.emit({"shape": shape, "known": found is not None, "price_per_hr": on_demand, "spot_price_per_hr": spot,
            "available": found.available if found else None},
           lambda: click.echo(f"{shape}: {_fmt_money(on_demand)}/hr" if on_demand is not None
                              else f"{shape}: price unknown"))


@click.command()
@click.argument("instance_id")
@click.argument("duration", required=False)
@click.option("--until", metavar="ISO8601", help="Set the auto-stop to exactly this time, earlier or later.")
@click.option("--never", is_flag=True, help="Remove the auto-stop entirely.")
@click.option("-y", "--yes", is_flag=True)
@click.pass_obj
def extend(o: Ctx, instance_id: str, duration: str | None, until: str | None, never: bool, yes: bool) -> None:
    """Move a running instance's auto-stop (--max-runtime).

        podctl extend ID          # show current auto-stop and cost so far
        podctl extend ID 2h       # +2h on top of the current stop time
        podctl extend ID --until 2027-01-31T18:00:00Z   # exactly then, earlier or later
        podctl extend ID --never  # remove the auto-stop

    With --json, prints the instance as the provider reports it afterwards.
    """
    if sum(map(bool, (duration, until, never))) > 1:
        raise click.UsageError("give one of DURATION, --until or --never")
    i = o.provider.get_instance(instance_id)
    now = datetime.now(timezone.utc)
    rate = i.cost_per_hr or Decimal(0)
    if never:
        if not yes:
            click.confirm(f"remove auto-stop from {instance_id}? It will bill {_fmt_money(rate)}/hr "
                          "until you destroy it", abort=True, err=True)
        _report(o, o.provider.set_auto_stop(instance_id, None), "auto-stop removed")
        return
    base = i.stop_at if i.stop_at and i.stop_at > now else now  # no/overdue stop: count from now
    if until is not None:
        new_stop = _until(until, now)
    elif duration is not None:
        new_stop = base + timedelta(seconds=_positive(duration))
    else:
        _report(o, i, "current")
        return
    delta_h = (new_stop - base).total_seconds() / 3600
    cost = rate * Decimal(str(delta_h))
    change = f"{'+' if cost >= 0 else '-'}{_fmt_money(abs(cost), 2)}"
    if not yes:
        click.confirm(f"move auto-stop of {instance_id} by {delta_h:+.2f}h: {_fmt_stop(i.stop_at, short=True)} -> "
                      f"{_fmt_stop(new_stop, short=True)}, {change}?", abort=True, err=True)
    _report(o, o.provider.set_auto_stop(instance_id, new_stop),
            f"{'extended' if delta_h >= 0 else 'shortened'} by {abs(delta_h):g}h ({change})")


def _positive(duration: str) -> int:
    """Seconds. Raises click.BadParameter for zero, ``never`` and negative durations."""
    secs = _duration(duration)
    if not secs or secs < 0:
        raise click.BadParameter("give a positive duration like 30m or 2h (or --until, or --never)")
    return secs


def _until(text: str, now: datetime) -> datetime:
    """The time given to ``--until``. Raises click.BadParameter if it has no zone or is past."""
    at = _parse_iso(text)
    if at is None or at.tzinfo is None:
        raise click.BadParameter(f"--until needs an ISO time with a zone, like 2027-01-31T18:00:00Z; got {text!r}")
    if at <= now:
        raise click.BadParameter(f"--until {text} is in the past; to stop now use `podctl destroy`")
    return at


def _report(o: Ctx, inst: Instance, label: str) -> None:
    """What ``extend`` prints (just the instance with ``--json``): hours and cost so far, and
    the total if the pod runs to its auto-stop."""
    if o.as_json:
        o.emit(inst)
        return
    now = datetime.now(timezone.utc)
    rate = inst.cost_per_hr or Decimal(0)
    started = _parse_iso(inst.extra.get("startedAt")) or inst.created_at or now

    def hours(a: datetime, b: datetime) -> Decimal:
        return Decimal(str(max((b - a).total_seconds(), 0) / 3600))

    click.echo(f"{inst.id} ({inst.shape}, {_fmt_money(rate)}/hr): {label}")
    click.echo(f"  running since:  {started.astimezone():%Y-%m-%d %H:%M} "
               f"({hours(started, now):.1f}h, {_fmt_money(rate * hours(started, now), 2)} so far)")
    if inst.stop_at:
        click.echo(f"  auto-stop:      {_fmt_stop(inst.stop_at)}")
        click.echo(f"  total if it runs to auto-stop: {hours(started, inst.stop_at):.1f}h, "
                   f"{_fmt_money(rate * hours(started, inst.stop_at), 2)}")
    else:
        click.echo("  auto-stop:      never; billed until you `podctl destroy` it")
    click.echo("  (compute only; volume storage is billed separately)")


@click.command()
@click.pass_obj
def balance(o: Ctx) -> None:
    """Account balance and burn rate."""
    b = o.provider.balance()

    def table() -> None:
        click.echo(f"balance:     {_fmt_money(b.balance, 2)} {b.currency}")
        click.echo(f"spend/hr:    {_fmt_money(b.spend_per_hr)}")
        if b.spend_limit is not None:
            click.echo(f"spend limit: {_fmt_money(b.spend_limit, 2)}")
        h = b.hours_remaining
        click.echo(f"runway:      {'∞' if h is None else f'{h:.1f} h'}")

    o.emit({**to_jsonable(b), "hours_remaining": b.hours_remaining}, table)

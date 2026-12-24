"""``podctl ls``, ``show``, ``create``, ``destroy``, ``stop`` and ``start``: single instances."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import click

from ..models import Instance, Status, to_jsonable
from ..state import forget
from .common import Ctx, _fmt_money, _fmt_stop, _table
from .money import _guard_cost, still_billing
from .pod_options import _build_spec, _spec_options


@click.command("ls")
@click.option("-a", "--all", "show_all", is_flag=True, help="Include stopped/terminated.")
@click.pass_obj
def ls(o: Ctx, show_all: bool) -> None:
    """List your instances and what they cost."""
    res = o.provider.list_instances()
    if not show_all:
        res = [i for i in res if i.status not in (Status.TERMINATED,)]
    total = sum((i.cost_per_hr or Decimal(0) for i in res if i.status in (Status.RUNNING, Status.PENDING)), Decimal(0))

    def table() -> None:
        _table(
            [[i.id, i.name, i.status.value, i.shape, i.vcpus, i.memory_gb, i.gpu_count or "",
              _fmt_money(i.cost_per_hr), _fmt_stop(i.stop_at, short=True),
              f"{i.ssh.host}:{i.ssh.port}" if i.ssh else "", i.image] for i in res],
            ["ID", "NAME", "STATUS", "SHAPE", "VCPU", "RAM_GB", "GPU", "$/HR", "AUTO-STOP", "SSH", "IMAGE"],
        )
        click.echo(f"\n{len(res)} instance(s), burning {_fmt_money(total)}/hr")

    o.emit({"instances": res, "total_cost_per_hr": total}, table)


@click.command()
@click.argument("instance_id")
@click.pass_obj
def show(o: Ctx, instance_id: str) -> None:
    """Show one instance (full detail)."""
    i = o.provider.get_instance(instance_id)
    click.echo(json.dumps(to_jsonable(i), indent=2))


@click.command()
@_spec_options
@click.option("--wait/--no-wait", default=True, show_default=True, help="Wait until running.")
@click.pass_obj
def create(o: Ctx, wait: bool, yes: bool, allow_unknown_price: bool, **kw: Any) -> None:
    """Create an instance (asks before spending money)."""
    spec = _build_spec(o, **kw)
    _guard_cost(o, spec, yes, "create", allow_unknown=allow_unknown_price)
    inst = o.provider.create_instance(spec)
    click.echo(f"created {inst.id}", err=True)
    if wait:
        last: list[str | None] = [None]

        def poll(i: Instance) -> None:
            if i.raw_status != last[0]:
                click.echo(f"  {i.raw_status}", err=True)
                last[0] = i.raw_status

        with still_billing(inst.id):
            inst = o.provider.wait_until_usable(inst.id, require_ssh=False, on_poll=poll)
    o.emit(inst, lambda: click.echo(f"{inst.id}  {inst.status.value}  "
                                    f"ssh: {inst.ssh.user}@{inst.ssh.host} -p {inst.ssh.port}" if inst.ssh else inst.id))


@click.command()
@click.argument("instance_ids", nargs=-1, required=True)
@click.option("-y", "--yes", is_flag=True)
@click.pass_obj
def destroy(o: Ctx, instance_ids: tuple[str, ...], yes: bool) -> None:
    """Terminate instances (irreversible; disks are deleted)."""
    for iid in instance_ids:
        inst = o.provider.get_instance(iid)
        if not yes:
            click.confirm(f"destroy {inst.id} ({inst.name}, {inst.status.value}, "
                          f"{_fmt_money(inst.cost_per_hr)}/hr)? This deletes its disk", abort=True, err=True)
        o.provider.destroy_instance(iid)
        click.echo(f"destroyed {iid}")
        try:
            forget(iid)
        except OSError as e:  # the pod is gone, which is what matters
            click.secho(f"warning: couldn't drop {iid} from the local model list: {e}", fg="yellow", err=True)


@click.command()
@click.argument("instance_id")
@click.pass_obj
def stop(o: Ctx, instance_id: str) -> None:
    """Stop an instance (keeps disk, may still bill for storage)."""
    o.provider.stop_instance(instance_id)
    click.echo(f"stopped {instance_id}")


@click.command()
@click.argument("instance_id")
@click.pass_obj
def start(o: Ctx, instance_id: str) -> None:
    """Start a stopped instance."""
    o.provider.start_instance(instance_id)
    click.echo(f"started {instance_id}")

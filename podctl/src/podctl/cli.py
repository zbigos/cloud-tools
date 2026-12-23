"""``podctl`` command line. Thin layer over the library."""

from __future__ import annotations

import getpass
import json
import logging
import shlex
import sys
from decimal import Decimal
from pathlib import Path

import click

from . import __version__
from .config import Config
from .credentials import CredentialError, KeyringSource, Scope
from .models import InstanceSpec, Kind, Status, to_jsonable
from .providers import available, get_provider_class
from .providers.base import Provider, ProviderError


class Ctx:
    def __init__(self, provider_name: str | None, as_json: bool, config_path: Path | None):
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

    def setting(self, key, default=None):
        return self.cfg.provider_settings(self.provider_name).get(key, default)

    def emit(self, obj, table=None):
        if self.as_json:
            click.echo(json.dumps(to_jsonable(obj), indent=2))
        elif table:
            table()


def _fmt_money(v, places=3):
    return "-" if v is None else f"${Decimal(v):.{places}f}"


def _table(rows: list[list], headers: list[str]):
    rows = [[("" if c is None else str(c)) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    click.echo("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    for r in rows:
        click.echo("  ".join(c.ljust(w) for c, w in zip(r, widths)))


class PodctlGroup(click.Group):
    """Turns library errors into clean one-line messages instead of tracebacks."""

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except (CredentialError, ProviderError, KeyError, TimeoutError, NotImplementedError) as e:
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
def main(ctx, provider, as_json, config_path, verbose):
    """Rent and drive cloud compute from one CLI."""
    logging.basicConfig(level=[logging.WARNING, logging.INFO, logging.DEBUG][min(verbose, 2)], format="%(message)s")
    ctx.obj = Ctx(provider, as_json, config_path)


# ---------------------------------------------------------------- read -----
@main.command()
@click.option("--kind", type=click.Choice(["cpu", "gpu"]), help="Only CPU or GPU shapes.")
@click.option("--available/--all", "only_available", default=True, show_default=True)
@click.option("--max-price", type=float, help="Max on-demand $/hr.")
@click.pass_obj
def shapes(o: Ctx, kind, only_available, max_price):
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


@main.command("ls")
@click.option("-a", "--all", "show_all", is_flag=True, help="Include stopped/terminated.")
@click.pass_obj
def ls(o: Ctx, show_all):
    """List your instances and what they cost."""
    res = o.provider.list_instances()
    if not show_all:
        res = [i for i in res if i.status not in (Status.TERMINATED,)]
    total = sum((i.cost_per_hr or 0 for i in res if i.status in (Status.RUNNING, Status.PENDING)), Decimal(0))

    def table():
        _table(
            [[i.id, i.name, i.status.value, i.shape, i.vcpus, i.memory_gb, i.gpu_count or "",
              _fmt_money(i.cost_per_hr), _fmt_stop(i.stop_at, short=True),
              f"{i.ssh.host}:{i.ssh.port}" if i.ssh else "", i.image] for i in res],
            ["ID", "NAME", "STATUS", "SHAPE", "VCPU", "RAM_GB", "GPU", "$/HR", "AUTO-STOP", "SSH", "IMAGE"],
        )
        click.echo(f"\n{len(res)} instance(s), burning {_fmt_money(total)}/hr")

    o.emit({"instances": res, "total_cost_per_hr": total}, table)


@main.command()
@click.argument("instance_id")
@click.pass_obj
def show(o: Ctx, instance_id):
    """Show one instance (full detail)."""
    i = o.provider.get_instance(instance_id)
    click.echo(json.dumps(to_jsonable(i), indent=2))


@main.command()
@click.pass_obj
def balance(o: Ctx):
    """Account balance and burn rate."""
    b = o.provider.balance()

    def table():
        click.echo(f"balance:     {_fmt_money(b.balance, 2)} {b.currency}")
        click.echo(f"spend/hr:    {_fmt_money(b.spend_per_hr)}")
        if b.spend_limit is not None:
            click.echo(f"spend limit: {_fmt_money(b.spend_limit, 2)}")
        h = b.hours_remaining
        click.echo(f"runway:      {'∞' if h is None else f'{h:.1f} h'}")

    o.emit({**to_jsonable(b), "hours_remaining": b.hours_remaining}, table)


# --------------------------------------------------------------- write -----
def _spec_options(f):
    opts = [
        click.option("--shape", required=True, help="Shape id from `podctl shapes`."),
        click.option("--image", default=None, help="Container image (default: provider's default_image)."),
        click.option("--name"),
        click.option("--disk", "disk_gb", type=int, default=10, show_default=True),
        click.option("--env", "env", multiple=True, metavar="K=V"),
        click.option("--spot", is_flag=True, help="Interruptible/spot pricing."),
        click.option("--region"),
        click.option("--ssh-key", "ssh_key", type=click.Path(path_type=Path),
                     help="Private key (pubkey = <key>.pub). Default from config or ~/.ssh/id_ed25519."),
        click.option("--bootstrap-ssh/--no-bootstrap-ssh", default=None,
                     help="Install+start sshd via start command. Default: provider decides by image."),
        click.option("--max-runtime", "max_runtime", default=None, metavar="DURATION",
                     help="Auto-STOP the pod after DURATION (e.g. 30m, 2h; 0 = never). Stopping wipes everything "
                          "outside your volume. Default: default_max_runtime from config, else never "
                          "(2h for `run`). Push it back later with `podctl extend ID 2h`."),
        click.option("--volume", "volume", multiple=True, metavar="ID[:PATH]",
                     help="Attach a network volume by id or name (default path /workspace). Repeatable. "
                          "Default: default_volumes from config; --volume none to skip."),
        click.option("-y", "--yes", is_flag=True, help="Don't ask for confirmation."),
    ]
    for opt in reversed(opts):
        f = opt(f)
    return f


def _key_paths(o: Ctx, ssh_key: Path | None) -> tuple[Path, Path]:
    priv = Path(ssh_key or o.setting("ssh_private_key", "~/.ssh/id_ed25519")).expanduser()
    pub = Path(o.setting("ssh_public_key", f"{priv}.pub")).expanduser() if not ssh_key else Path(f"{priv}.pub")
    if not pub.exists():
        raise click.ClickException(f"no SSH public key at {pub}; generate with: ssh-keygen -t ed25519")
    return priv, pub


def _fmt_stop(at, short: bool = False) -> str:
    """Auto-stop time in local time plus how far away it is."""
    if at is None:
        return "-" if short else "never"
    from datetime import datetime, timezone
    left = (at - datetime.now(timezone.utc)).total_seconds()
    rel = "overdue" if left < 0 else (f"{left / 3600:.1f}h" if left >= 3600 else f"{left / 60:.0f}m")
    local = at.astimezone()
    return f"{local:%H:%M} ({rel})" if short else f"{local:%Y-%m-%d %H:%M %Z} (in {rel})"


def _runtime(o: Ctx, flag: str | None) -> int | None:
    """--max-runtime if given, else config default_max_runtime, else no auto-stop."""
    return _duration(flag if flag is not None else str(o.setting("default_max_runtime", "0")))


def _duration(s: str | None) -> int | None:
    if s is None or s.lower() in ("0", "", "none", "never", "off"):
        return None
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    try:
        return int(float(s[:-1]) * mult[s[-1]]) if s[-1] in mult else int(s)
    except (ValueError, KeyError):
        raise click.BadParameter(f"bad duration {s!r}; use e.g. 90s, 30m, 2h") from None


def _build_spec(o: Ctx, *, shape, image, name, disk_gb, env, spot, region, ssh_key, bootstrap_ssh,
                max_runtime=None, volume=(), start_cmd=None):
    _, pub = _key_paths(o, ssh_key)
    if volume == ("none",):
        volume = ()
    elif not volume:
        volume = tuple(o.setting("default_volumes", []))  # e.g. ["my-vol:/workspace"] in config
    vols = [(v.split(":", 1)[0], v.split(":", 1)[1] if ":" in v else "/workspace") for v in volume]
    envd = {}
    for kv in env:
        if "=" not in kv:
            raise click.BadParameter(f"--env expects K=V, got {kv!r}")
        k, v = kv.split("=", 1)
        envd[k] = v
    image = image or o.setting("default_image") or getattr(o.provider, "default_image", None)
    if not image:
        raise click.UsageError("--image required (no default_image configured)")
    return InstanceSpec(
        shape=shape, image=image, name=name, disk_gb=disk_gb, env=envd, spot=spot, region=region,
        ssh_public_key=pub.read_text().strip(), start_cmd=start_cmd, max_runtime_s=_runtime(o, max_runtime), volumes=vols,
        provider_options={"bootstrap_ssh": bootstrap_ssh},
    )


def _guard_cost(o: Ctx, spec: InstanceSpec, yes: bool, what: str):
    """Show price, enforce max_cost_per_hr, ask before spending money."""
    shape = o.provider.find_shape(spec.shape)
    price = None
    if shape:
        price = shape.spot_price_per_hr if spec.spot else shape.price_per_hr
    limit = o.setting("max_cost_per_hr")
    if limit is not None and price is not None and price > Decimal(str(limit)):
        raise click.ClickException(f"{spec.shape} costs ${price}/hr > max_cost_per_hr ${limit} (config)")
    msg = f"{what} {spec.shape} [{spec.image}] on {o.provider_name} at {_fmt_money(price)}/hr"
    if shape is None:
        msg += "  (shape not in catalogue; price unknown)"
    if spec.max_runtime_s:
        from datetime import datetime, timedelta, timezone
        at = datetime.now(timezone.utc) + timedelta(seconds=spec.max_runtime_s)
        msg += f"\n  auto-stop: {_fmt_stop(at)}; stopping wipes everything outside your volume"
    else:
        msg += "\n  auto-stop: never; billed until you `podctl destroy` it"
    if not yes:
        click.confirm(msg + "?", abort=True, err=True)
    else:
        click.echo(msg, err=True)


@main.command()
@_spec_options
@click.option("--wait/--no-wait", default=True, show_default=True, help="Wait until running.")
@click.pass_obj
def create(o: Ctx, wait, yes, **kw):
    """Create an instance (asks before spending money)."""
    spec = _build_spec(o, **kw)
    _guard_cost(o, spec, yes, "create")
    inst = o.provider.create_instance(spec)
    click.echo(f"created {inst.id}", err=True)
    if wait:
        last: list = [None]

        def poll(i):
            if i.raw_status != last[0]:
                click.echo(f"  {i.raw_status}", err=True)
                last[0] = i.raw_status

        inst = o.provider.wait_until_usable(inst.id, require_ssh=False, on_poll=poll)
    o.emit(inst, lambda: click.echo(f"{inst.id}  {inst.status.value}  "
                                    f"ssh: {inst.ssh.user}@{inst.ssh.host} -p {inst.ssh.port}" if inst.ssh else inst.id))


@main.command()
@click.argument("instance_ids", nargs=-1, required=True)
@click.option("-y", "--yes", is_flag=True)
@click.pass_obj
def destroy(o: Ctx, instance_ids: tuple[str, ...], yes: bool) -> None:
    """Terminate instances (irreversible; disks are deleted)."""
    from .state import forget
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


@main.command()
@click.argument("instance_id")
@click.argument("duration", required=False)
@click.option("--never", is_flag=True, help="Remove the auto-stop entirely.")
@click.option("-y", "--yes", is_flag=True)
@click.pass_obj
def extend(o: Ctx, instance_id, duration, never, yes):
    """Push a running instance's auto-stop (--max-runtime) back by DURATION.

        podctl extend ID          # show current auto-stop and cost so far
        podctl extend ID 2h       # +2h on top of the current stop time
        podctl extend ID --never  # remove the auto-stop
    """
    from datetime import datetime, timedelta, timezone
    i = o.provider.get_instance(instance_id)
    now = datetime.now(timezone.utc)
    rate = i.cost_per_hr or Decimal(0)
    started = _parse_iso(i.extra.get("startedAt")) or i.created_at or now

    def hours(a, b):
        return Decimal(str(max((b - a).total_seconds(), 0) / 3600))

    def report(inst, label):
        click.echo(f"{instance_id} ({inst.shape}, {_fmt_money(rate)}/hr): {label}")
        click.echo(f"  running since:  {started.astimezone():%Y-%m-%d %H:%M} "
                   f"({hours(started, now):.1f}h, {_fmt_money(rate * hours(started, now), 2)} so far)")
        if inst.stop_at:
            click.echo(f"  auto-stop:      {_fmt_stop(inst.stop_at)}")
            click.echo(f"  total if it runs to auto-stop: {hours(started, inst.stop_at):.1f}h, "
                       f"{_fmt_money(rate * hours(started, inst.stop_at), 2)}")
        else:
            click.echo("  auto-stop:      never; billed until you `podctl destroy` it")
        click.echo("  (compute only; volume storage is billed separately)")

    if never:
        if not yes:
            click.confirm(f"remove auto-stop from {instance_id}? It will bill {_fmt_money(rate)}/hr "
                          "until you destroy it", abort=True, err=True)
        report(o.provider.set_auto_stop(instance_id, None), "auto-stop removed")
        return
    if duration is None:
        report(i, "current")
        return
    secs = _duration(duration)
    if not secs:
        raise click.BadParameter("give a positive duration like 30m or 2h (or --never)")
    base = i.stop_at if i.stop_at and i.stop_at > now else now  # no/overdue stop: count from now
    new_stop = base + timedelta(seconds=secs)
    add_cost = rate * hours(base, new_stop)
    msg = (f"extend {instance_id} by {secs / 3600:g}h: auto-stop {_fmt_stop(i.stop_at, short=True)} -> "
           f"{_fmt_stop(new_stop, short=True)}, +{_fmt_money(add_cost, 2)}")
    if not yes:
        click.confirm(msg + "?", abort=True, err=True)
    report(o.provider.set_auto_stop(instance_id, new_stop), f"extended by {secs / 3600:g}h (+{_fmt_money(add_cost, 2)})")


def _parse_iso(v):
    from datetime import datetime
    if not v:
        return None
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None


@main.command()
@click.argument("instance_id")
@click.pass_obj
def stop(o: Ctx, instance_id):
    """Stop an instance (keeps disk, may still bill for storage)."""
    o.provider.stop_instance(instance_id)
    click.echo(f"stopped {instance_id}")


@main.command()
@click.argument("instance_id")
@click.pass_obj
def start(o: Ctx, instance_id):
    """Start a stopped instance."""
    o.provider.start_instance(instance_id)
    click.echo(f"started {instance_id}")


# ------------------------------------------------------------ workloads ----
@main.command(name="ssh")
@click.argument("instance_id")
@click.option("--ssh-key", type=click.Path(path_type=Path))
@click.pass_obj
def ssh_cmd(o: Ctx, instance_id, ssh_key):
    """Interactive shell on an instance."""
    from .workload import SSHTarget, ssh_interactive
    priv, _ = _key_paths(o, ssh_key)
    sys.exit(ssh_interactive(SSHTarget.from_instance(o.provider.get_instance(instance_id), priv)))


@main.command(name="exec", context_settings={"ignore_unknown_options": True})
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
    from .workload import SSHTarget, ssh_exec
    priv, _ = _key_paths(o, ssh_key)
    t = SSHTarget.from_instance(o.provider.get_instance(instance_id), priv)
    line = command[0] if len(command) == 1 else shlex.join(command)
    sys.exit(ssh_exec(t, line, cwd=cwd))


@main.command(context_settings={"ignore_unknown_options": True})
@_spec_options
@click.option("--upload", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Local dir copied to /workspace/job before running.")
@click.option("--download", nargs=2, type=(str, click.Path(path_type=Path)), metavar="REMOTE LOCAL",
              help="Fetch REMOTE (relative to /workspace/job) into LOCAL dir afterwards.")
@click.option("--keep", is_flag=True, help="Don't destroy the instance afterwards.")
@click.argument("command", nargs=-1, required=True, type=click.UNPROCESSED)
@click.pass_obj
def run(o: Ctx, command, upload, download, keep, yes, **kw):
    """One-shot: create, run COMMAND over ssh, (fetch results), destroy.

        podctl run --shape cpu3c-2-4 -- 'nproc && python3 -c "print(2**100)"'
    """
    from . import workload
    priv, _ = _key_paths(o, kw.get("ssh_key"))
    if kw.get("max_runtime") is None:
        kw["max_runtime"] = "2h"  # dead-man's switch if this process dies before cleanup
    spec = _build_spec(o, **kw)
    _guard_cost(o, spec, yes, "run on")
    rc = workload.run(o.provider, spec, " ".join(command), key_path=priv, upload=upload,
                      download=download, keep=keep, say=lambda m: click.echo(m, err=True))
    sys.exit(rc)


# --------------------------------------------------------------- models ----
@main.group()
def model():
    """Serve LLMs with vLLM or llama.cpp on GPU pods (weights cached on your volume)."""


@model.command("list")
@click.pass_obj
def model_list(o: Ctx):
    """Model presets."""
    from .serve import PRESETS
    o.emit(list(PRESETS.values()), lambda: _table(
        [[p.key, p.repo, p.engine, p.shape or "auto", f"{p.vram_gb} GB", f"~{p.disk_gb} GB", p.note] for p in PRESETS.values()],
        ["MODEL", "HF REPO", "ENGINE", "GPU SHAPE", "GPU MEM", "DISK", "NOTES"]))


@model.command("up")
@click.argument("name")
@click.option("--shape", default="auto", show_default=True,
              help="GPU shape (gpu:<id>[:count]) or 'auto' = cheapest available that fits.")
@click.option("--vram", type=int, help="Override total GPU GB needed (required for hf:<repo>).")
@click.option("--parallel", type=int,
              help="Concurrent sequences allowed (llama: --parallel, vLLM: --max-num-seqs). "
                   "Default: engine default. Slots share one GPU and one KV cache, so more than "
                   "2-4 usually causes preemption/recompute thrash, not speed. glimmer-1.5 presets "
                   "set --kv-unified, so slots share the full --context pool instead of splitting it.")
@click.option("--context", type=int,
              help="Context/KV-pool ceiling in tokens (llama: -c, vLLM: --max-model-len). "
                   "Default: preset value. A bigger pool fits more concurrent long contexts; "
                   "it costs VRAM, so stay well clear of the card's total.")
@click.option("--engine-arg", "--vllm-arg", "engine_args", multiple=True,
              help="Extra arg for the preset's engine, vLLM or llama-server (repeatable), "
                   "e.g. --engine-arg=--max-model-len=32768 or --engine-arg=-c --engine-arg=32768")
@click.option("--revision", help="HF revision/commit to pin.")
@click.option("--volume", multiple=True, metavar="ID[:PATH]", help="Default: default_volumes from config.")
@click.option("--public", is_flag=True, help="Also expose the API via the provider's HTTPS proxy (API-key protected).")
@click.option("--max-runtime", default=None, metavar="DURATION",
              help="Auto-stop after DURATION (0 = never). Default: default_max_runtime from config, else never.")
@click.option("--max-price", type=float, help="Max $/hr for --shape auto.")
@click.option("--no-follow", is_flag=True, help="Return after creating; don't stream boot progress.")
@click.option("--ssh-key", type=click.Path(path_type=Path))
@click.option("-y", "--yes", is_flag=True)
@click.pass_obj
def model_up(o: Ctx, name, shape, vram, parallel, context, engine_args, revision, volume, public, max_runtime, max_price,
             no_follow, ssh_key, yes):
    """Start a fresh GPU pod that downloads NAME to the volume (once) and serves it.

        podctl model up glimmer
        podctl model up glimmer-1.5                 # llama.cpp + GGUF
        podctl model up glimmer-1.5-1.8Mctx     # pinned GPU + baked-in -c / --parallel
        podctl model up glm-5.2-fp8 --shape "gpu:NVIDIA H200:8"
        podctl model up hf:Qwen/Qwen3-8B --vram 24
    """
    from . import serve, sizing
    from .workload import SSHTarget, wait_for_ssh
    p = o.provider
    preset = serve.preset_for(name, vram_gb=vram, extra_args=list(engine_args),
                              parallel=parallel, context=context)
    shape_id, n = serve.resolve_shape(p, preset, shape,
                                      Decimal(str(max_price)) if max_price else None)
    priv, pub = _key_paths(o, ssh_key)
    vols = volume or tuple(o.setting("default_volumes", []))
    vols = [] if vols == ("none",) else [(v.split(":", 1)[0], v.split(":", 1)[1] if ":" in v else "/workspace") for v in vols]
    if not vols:
        click.secho("warning: no volume; the model downloads to container disk and is lost on destroy", fg="yellow", err=True)
    api_key = serve.new_api_key() if public else None
    spec = serve.build_serve_spec(
        preset, shape_id, n, ssh_public_key=pub.read_text().strip(), volumes=vols, public=public,
        api_key=api_key, hf_token=serve.hf_token(p), revision=revision, max_runtime_s=_runtime(o, max_runtime))
    click.echo(f"model {preset.key}: {preset.repo} -> {serve.MODELS_ROOT}/{preset.repo}", err=True)
    _guard_cost(o, spec, yes, "serve on")
    inst = p.create_instance(spec)
    serve.remember(inst.id, model=preset.key, repo=preset.repo, served_name=preset.served_name,
                   api_key=api_key, public=public, **sizing.configured(preset.engine, preset.args))
    click.echo(f"created {inst.id}", err=True)
    if no_follow:
        click.echo(f"follow with: podctl model status {inst.id}", err=True)
        return
    seen: list = [None]

    def poll(i):
        if i.raw_status != seen[0]:
            click.echo(f"  pod: {i.raw_status}", err=True)
            seen[0] = i.raw_status

    inst = p.wait_until_usable(inst.id, require_ssh=True, timeout=1800, on_poll=poll)
    t = SSHTarget.from_instance(inst, priv)
    wait_for_ssh(t, timeout=600)
    final = serve.follow_boot(t, timeout=4 * 3600, say=lambda m: click.echo(m, err=True))
    if final != "ready":
        raise click.ClickException(f"{inst.id}: {final}. Pod left running for debugging: "
                                   f"podctl model logs {inst.id} / podctl destroy {inst.id}")
    _print_endpoints(o, inst)


def _print_endpoints(o: Ctx, inst):
    from . import serve
    info = serve.recall(inst.id)
    click.echo(f"\n{inst.id} is serving {info.get('served_name', '?')} (OpenAI-compatible)")
    click.echo(f"  quick test:  podctl model ask {inst.id} 'hello'")
    click.echo(f"  tunnel:      podctl model tunnel {inst.id}   -> http://localhost:{serve.PORT}/v1")
    if info.get("public"):
        click.echo(f"  public:      {serve.public_url(o.provider, inst)}/v1")
        click.echo(f"  api key:     {info.get('api_key')}   (also in {serve.STATE_FILE})")
    click.echo(f"  stop paying: podctl destroy {inst.id}   (model stays on the volume)")


def _target(o: Ctx, instance_id, ssh_key=None):
    from .workload import SSHTarget
    priv, _ = _key_paths(o, ssh_key)
    return SSHTarget.from_instance(o.provider.get_instance(instance_id), priv)


@model.command("status")
@click.argument("instance_id")
@click.pass_obj
def model_status(o: Ctx, instance_id):
    """Boot phase (sshd / downloading / loading / ready / failed)."""
    from . import serve
    t = _target(o, instance_id)
    ph = serve.phase(t)
    click.echo(ph)
    if ph == "ready":
        _print_endpoints(o, o.provider.get_instance(instance_id))


@model.command("logs")
@click.argument("instance_id")
@click.option("-f", "--follow", is_flag=True)
@click.option("-n", "lines", default=50, show_default=True)
@click.pass_obj
def model_logs(o: Ctx, instance_id, follow, lines):
    """Boot + engine log."""
    from .workload import ssh_exec
    t = _target(o, instance_id)
    sys.exit(ssh_exec(t, f"tail -n {lines} {'-F ' if follow else ''}/var/log/podctl-serve.log"))


@model.command("tunnel")
@click.argument("instance_id")
@click.option("--local-port", default=8000, show_default=True)
@click.option("--no-log", is_flag=True, help="Don't log requests / token usage to stderr.")
@click.pass_obj
def model_tunnel(o: Ctx, instance_id, local_port, no_log):
    """Forward localhost:PORT to the pod's API via a logging proxy (Ctrl-C to close).

    The SSH forward lands on a throwaway local port and a local proxy sits in
    front of it on --local-port, logging each request's latest message
    and, after the response, its reasoning/output token counts and tok/s.
    """
    import subprocess
    from . import serve, tunnel
    t = _target(o, instance_id)
    info = serve.recall(instance_id)
    backend_port = tunnel.free_port()
    args = t.base_args()
    args[1:1] = ["-N", "-L", f"{backend_port}:127.0.0.1:{serve.PORT}"]
    click.echo(f"http://localhost:{local_port}/v1  model={info.get('served_name', '?')}"
               + ("  (needs the api key: podctl model info)" if info.get("api_key") else ""), err=True)
    proc = subprocess.Popen(args)
    try:
        try:
            tunnel.wait_for_port(backend_port, proc=proc)
            proxy = tunnel.TunnelProxy(local_port, backend_port,
                                       say=lambda m: click.echo(m, err=True),
                                       log_requests=not no_log)
        except (TimeoutError, RuntimeError, OSError) as e:
            raise click.ClickException(str(e)) from None
        try:
            proxy.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            proxy.server_close()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


@model.command("ask")
@click.argument("instance_id")
@click.argument("prompt")
@click.option("--max-tokens", default=8192, show_default=True,
              help="Reply cap, reasoning included. Reasoning models need thousands.")
@click.pass_obj
def model_ask(o: Ctx, instance_id, prompt, max_tokens):
    """One chat request (runs curl on the pod over ssh; no tunnel needed)."""
    from . import serve
    t = _target(o, instance_id)
    info = serve.recall(instance_id)
    name = info.get("served_name")
    if not name:  # pod started elsewhere: ask the server what it serves
        import subprocess
        out = subprocess.run(t.base_args() + [f"curl -s 127.0.0.1:{serve.PORT}/v1/models"],
                             capture_output=True, text=True).stdout
        try:
            name = json.loads(out)["data"][0]["id"]
        except (ValueError, KeyError, IndexError):
            raise click.ClickException("couldn't determine served model (is it ready? podctl model status)") from None
    click.echo(serve.ask(t, name, prompt, api_key=info.get("api_key"), max_tokens=max_tokens))


@model.command("info")
@click.argument("instance_id")
@click.pass_obj
def model_info(o: Ctx, instance_id):
    """Endpoints (and API key, if public)."""
    _print_endpoints(o, o.provider.get_instance(instance_id))


# ---------------------------------------------------------- credentials ----
@main.group()
def creds():
    """Inspect and store API keys (values are never printed)."""


@creds.command("status")
@click.pass_obj
def creds_status(o: Ctx):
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
def creds_set(provider, scope):
    """Store a key in the OS keyring (prompted, not echoed, not in shell history)."""
    value = getpass.getpass(f"{provider} {scope} key: ")
    if not value.strip():
        raise click.ClickException("empty key")
    KeyringSource().set(provider, Scope(scope), value)
    click.echo(f"stored in keyring as podctl/{provider}:{scope}")


@creds.command("delete")
@click.argument("provider")
@click.option("--scope", type=click.Choice([s.value for s in Scope]), required=True)
def creds_delete(provider, scope):
    KeyringSource().delete(provider, Scope(scope))
    click.echo("deleted")


@main.command()
@click.pass_obj
def volumes(o: Ctx):
    """List network volumes."""
    lv = getattr(o.provider, "list_volumes", None)
    if lv is None:
        raise click.ClickException(f"{o.provider_name} has no volume support")
    vs = lv()
    o.emit(vs, lambda: _table([[v.get("id"), v.get("name"), v.get("kind"), v.get("size") or "usage",
                                v.get("dataCenter") or "any", v.get("type")] for v in vs],
                              ["ID", "NAME", "KIND", "GB", "DC", "TYPE"]))


@main.command()
def providers():
    """List installed providers."""
    for name, cls in sorted(available().items()):
        click.echo(f"{name:<10} {cls.__module__}.{cls.__qualname__}")


if __name__ == "__main__":
    main()

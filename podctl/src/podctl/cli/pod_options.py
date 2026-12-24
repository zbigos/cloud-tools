"""The options ``create`` and ``run`` share, and the :class:`InstanceSpec` they add up to."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import click

from ..models import InstanceSpec
from .common import Ctx, _duration, _key_paths


def _spec_options(f: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator: add the options that describe a pod. Their values go to :func:`_build_spec`."""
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
        click.option("--allow-unknown-price", is_flag=True,
                     help="Create it even if max_cost_per_hr is set and the price can't be checked."),
        click.option("-y", "--yes", is_flag=True, help="Don't ask for confirmation."),
    ]
    for opt in reversed(opts):
        f = opt(f)
    return f


def _runtime(o: Ctx, flag: str | None) -> int | None:
    """--max-runtime if given, else config default_max_runtime, else no auto-stop."""
    return _duration(flag if flag is not None else str(o.setting("default_max_runtime", "0")))


def _build_spec(o: Ctx, *, shape: str, image: str | None, name: str | None, disk_gb: int, env: tuple[str, ...],
                spot: bool, region: str | None, ssh_key: Path | None, bootstrap_ssh: bool | None,
                max_runtime: str | None = None, volume: tuple[str, ...] = (),
                start_cmd: list[str] | None = None) -> InstanceSpec:
    """Turn the options of :func:`_spec_options` into a spec, with defaults from the config.
    Does not check the price: call ``_guard_cost`` before creating anything from it."""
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

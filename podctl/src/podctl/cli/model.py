"""``podctl model``: serve an LLM on a GPU pod, follow its boot, ask it something."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import click

from .. import state
from ..models import Instance
from ..serving import boot, sizing
from ..serving.ask import ask
from ..serving.gpu_shapes import resolve_shape
from ..serving.pod_spec import MODELS_ROOT, PORT, build_serve_spec, hf_token, new_api_key, public_url
from ..serving.presets import PRESETS, preset_for
from ..ssh import SSHTarget, ssh_exec, wait_for_ssh
from .common import Ctx, _key_paths, _table, _target
from .model_tunnel import model_claude, model_tunnel
from .money import _guard_cost, still_billing
from .pod_options import _runtime


@click.group()
def model() -> None:
    """Serve LLMs with vLLM or llama.cpp on GPU pods (weights cached on your volume)."""


@model.command("list")
@click.pass_obj
def model_list(o: Ctx) -> None:
    """Model presets."""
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
@click.option("--max-price", type=float, help="Max $/hr, also for pinned and explicit shapes.")
@click.option("--allow-unknown-price", is_flag=True, help="Go ahead even if a limit is set and the price can't be checked.")
@click.option("--no-follow", is_flag=True, help="Return after creating; don't stream boot progress.")
@click.option("--ssh-key", type=click.Path(path_type=Path))
@click.option("-y", "--yes", is_flag=True)
@click.pass_obj
def model_up(o: Ctx, name: str, shape: str, vram: int | None, parallel: int | None, context: int | None,
             engine_args: tuple[str, ...], revision: str | None, volume: tuple[str, ...], public: bool,
             max_runtime: str | None, max_price: float | None, allow_unknown_price: bool, no_follow: bool,
             ssh_key: Path | None, yes: bool) -> None:
    """Start a fresh GPU pod that downloads NAME to the volume (once) and serves it.

        podctl model up glimmer
        podctl model up glimmer-1.5                 # llama.cpp + GGUF
        podctl model up glimmer-1.5-1.8Mctx     # pinned GPU + baked-in -c / --parallel
        podctl model up glm-5.2-fp8 --shape "gpu:NVIDIA H200:8"
        podctl model up hf:Qwen/Qwen3-8B --vram 24
    """
    p = o.provider
    preset = preset_for(name, vram_gb=vram, extra_args=list(engine_args),
                              parallel=parallel, context=context)
    limit = Decimal(str(max_price)) if max_price is not None else None
    shape_id, n = resolve_shape(p, preset, shape, limit)
    priv, pub = _key_paths(o, ssh_key)
    wanted = volume or tuple(o.setting("default_volumes", []))
    vols = [] if wanted == ("none",) else [(v.split(":", 1)[0], v.split(":", 1)[1] if ":" in v else "/workspace")
                                           for v in wanted]
    if not vols:
        click.secho("warning: no volume; the model downloads to container disk and is lost on destroy", fg="yellow", err=True)
    api_key = new_api_key() if public else None
    spec = build_serve_spec(
        preset, shape_id, n, ssh_public_key=pub.read_text().strip(), volumes=vols, public=public,
        api_key=api_key, hf_token=hf_token(p), revision=revision, max_runtime_s=_runtime(o, max_runtime))
    click.echo(f"model {preset.key}: {preset.repo} -> {MODELS_ROOT}/{preset.repo}", err=True)
    _guard_cost(o, spec, yes, "serve on", allow_unknown=allow_unknown_price, max_price=limit)
    inst = p.create_instance(spec)
    click.echo(f"created {inst.id}", err=True)
    with still_billing(inst.id):  # an API key we fail to save, a boot timeout, Ctrl-C: always say what it costs
        state.remember(inst.id, model=preset.key, repo=preset.repo, served_name=preset.served_name,
                       api_key=api_key, public=public, **sizing.configured(preset.engine, preset.args))
        if no_follow:
            click.echo(f"follow with: podctl model status {inst.id}", err=True)
            return
        seen: list[str | None] = [None]

        def poll(i: Instance) -> None:
            if i.raw_status != seen[0]:
                click.echo(f"  pod: {i.raw_status}", err=True)
                seen[0] = i.raw_status

        inst = p.wait_until_usable(inst.id, require_ssh=True, timeout=1800, on_poll=poll)
        t = SSHTarget.from_instance(inst, priv)
        wait_for_ssh(t, timeout=600)
        final = boot.follow_boot(t, timeout=4 * 3600, say=lambda m: click.echo(m, err=True))
        if final != "ready":
            raise click.ClickException(f"{inst.id}: {final}. See what happened with: podctl model logs {inst.id}")
        _print_endpoints(o, inst)


def _print_endpoints(o: Ctx, inst: Instance) -> None:
    """How to use a pod that is up, what ``model up`` recorded about it, and how to stop paying."""
    info = state.recall(inst.id)
    click.echo(f"\n{inst.id} is serving {info.get('served_name', '?')} (OpenAI-compatible)")
    click.echo(f"  quick test:  podctl model ask {inst.id} 'hello'")
    click.echo(f"  tunnel:      podctl model tunnel {inst.id}   -> http://localhost:{PORT}/v1")
    click.echo(f"  claude code: podctl model claude {inst.id}")
    if info.get("public"):
        click.echo(f"  public:      {public_url(o.provider, inst)}/v1")
        click.echo(f"  api key:     {info.get('api_key')}   (also in {state.STATE_FILE})")
    click.echo(f"  stop paying: podctl destroy {inst.id}   (model stays on the volume)")


@model.command("status")
@click.argument("instance_id")
@click.pass_obj
def model_status(o: Ctx, instance_id: str) -> None:
    """Boot phase (sshd / downloading / loading / ready / failed)."""
    t = _target(o, instance_id)
    ph = boot.phase(t)
    click.echo(ph)
    if ph == "ready":
        _print_endpoints(o, o.provider.get_instance(instance_id))


@model.command("logs")
@click.argument("instance_id")
@click.option("-f", "--follow", is_flag=True)
@click.option("-n", "lines", default=50, show_default=True)
@click.pass_obj
def model_logs(o: Ctx, instance_id: str, follow: bool, lines: int) -> None:
    """Boot + engine log."""
    t = _target(o, instance_id)
    sys.exit(ssh_exec(t, f"tail -n {lines} {'-F ' if follow else ''}/var/log/podctl-serve.log"))


@model.command("ask")
@click.argument("instance_id")
@click.argument("prompt")
@click.option("--max-tokens", default=8192, show_default=True,
              help="Reply cap, reasoning included. Reasoning models need thousands.")
@click.pass_obj
def model_ask(o: Ctx, instance_id: str, prompt: str, max_tokens: int) -> None:
    """One chat request (runs curl on the pod over ssh; no tunnel needed)."""
    t = _target(o, instance_id)
    info = state.recall(instance_id)
    name = info.get("served_name")
    if not name:  # pod started elsewhere: ask the server what it serves
        out = subprocess.run(t.base_args() + [f"curl -s 127.0.0.1:{PORT}/v1/models"],
                             capture_output=True, text=True).stdout
        try:
            name = json.loads(out)["data"][0]["id"]
        except (ValueError, KeyError, IndexError):
            raise click.ClickException("couldn't determine served model (is it ready? podctl model status)") from None
    click.echo(ask(t, name, prompt, api_key=info.get("api_key"), max_tokens=max_tokens))


@model.command("info")
@click.argument("instance_id")
@click.pass_obj
def model_info(o: Ctx, instance_id: str) -> None:
    """Endpoints (and API key, if public)."""
    _print_endpoints(o, o.provider.get_instance(instance_id))


model.add_command(model_tunnel)
model.add_command(model_claude)

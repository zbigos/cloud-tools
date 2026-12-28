"""Model serving: shape picking, pod spec, and the real boot script run locally
with fake `hf` and `vllm` binaries."""

import os
import shutil
import subprocess
from decimal import Decimal

import pytest
import responses

from podctl import serve
from podctl.credentials import CredentialResolver, EnvSource
from podctl.models import Kind, Shape
from podctl.providers.runpod import API_BASE, RunPodProvider


class StubProvider:
    def __init__(self, shapes):
        self._s = shapes

    def list_shapes(self, kind=None):
        return [s for s in self._s if kind is None or s.kind is kind]


def gpu(id, mem, price, avail=True, max_count=8):
    return Shape("x", f"gpu:{id}", Kind.GPU, id, gpu_type=id, gpu_count=1, gpu_memory_gb=mem,
                 price_per_hr=Decimal(price), available=avail, extra={"max_count": max_count})


def test_pick_gpu_shape():
    p = StubProvider([gpu("A40", 48, "0.40"), gpu("H100", 80, "2.69"), gpu("A100", 80, "1.64"),
                      gpu("H200", 141, "3.99"), gpu("B200", 180, "5.99", avail=False)])
    s, n = serve.pick_gpu_shape(p, 80)
    assert (s.gpu_type, n) == ("A100", 1)
    s, n = serve.pick_gpu_shape(p, 1100)
    assert (s.gpu_type, n) == ("H200", 8)  # 8x141; B200 unavailable; A100x8=640 too small
    s, n = serve.pick_gpu_shape(p, 90)
    assert (s.gpu_type, n) == ("H200", 1)  # single GPU preferred over 2x A40, even if pricier
    s, n = serve.pick_gpu_shape(p, 90, max_price=Decimal("1.00"))
    assert (s.gpu_type, n) == ("A40", 2)  # ...unless the price cap rules it out
    assert serve.gpu_shape_id(s, n) == "gpu:A40:2"
    with pytest.raises(Exception, match="no available GPU"):
        serve.pick_gpu_shape(p, 80, max_price=Decimal("0.50"))


def test_serve_spec_and_runpod_body():
    preset = serve.preset_for("glm-5.2-fp8")
    spec = serve.build_serve_spec(preset, "gpu:NVIDIA H200:8", 8, ssh_public_key="ssh-ed25519 K",
                                  volumes=[("vol", "/workspace")], public=True, api_key="pk-x",
                                  hf_token=None, revision=None, max_runtime_s=3600)
    assert "--tensor-parallel-size 8" in spec.env["PODCTL_ENGINE_ARGS"]
    assert spec.env["PODCTL_MODEL_DIR"] == "/workspace/models/zai-org/GLM-5.2-FP8"
    assert spec.env["VLLM_API_KEY"] == "pk-x" and "HF_TOKEN" not in spec.env
    assert "8000/http" in spec.ports
    rp = RunPodProvider(CredentialResolver([EnvSource({"RUNPOD_READ_KEY": "r"})]))
    body = rp.build_create_body(spec)
    assert body["gpu"] == {"id": "NVIDIA H200", "count": 8}
    assert body["image"] == serve.VLLM_IMAGE and body["entrypoint"][:2] == ["bash", "-c"]
    assert "vllm serve" in body["entrypoint"][2]
    private = serve.build_serve_spec(serve.preset_for("glimmer"), "gpu:A100", 1, ssh_public_key="k", volumes=[],
                                     public=False, api_key=None, hf_token="hf_x", revision="abc", max_runtime_s=None)
    assert private.ports == ["22/tcp"] and private.disk_gb == 110 and private.env["HF_TOKEN"] == "hf_x"
    assert "--tensor-parallel-size" not in private.env["PODCTL_ENGINE_ARGS"]


def test_custom_model_needs_vram():
    with pytest.raises(Exception, match="--vram"):
        serve.preset_for("hf:org/model")
    p = serve.preset_for("hf:Qwen/Qwen3-8B", vram_gb=24, extra_args=["--max-model-len", "8192"])
    assert p.repo == "Qwen/Qwen3-8B" and p.args == ["--max-model-len", "8192"]


def test_script_syntax():
    from podctl.workload import ssh_bootstrap_cmd
    subprocess.run(["bash", "-n", "-c", serve.serve_script()], check=True)
    cmd = ssh_bootstrap_cmd()
    subprocess.run(["bash", "-n", "-c", cmd[2]], check=True)
    assert cmd[2].rstrip().endswith("exec sleep infinity")
    assert "exec sleep infinity" not in serve.serve_script().split("\n", 1)[0]  # bootstrap must return


@pytest.mark.skipif(not shutil.which("shellcheck"), reason="shellcheck not installed")
def test_scripts_shellcheck():
    from importlib import resources
    d = resources.files("podctl").joinpath("scripts")
    subprocess.run(["shellcheck", "-s", "bash", *(str(f) for f in d.iterdir() if f.name.endswith(".sh"))],
                   check=True)


FAKE_HF = """#!/bin/bash
# fake `hf download REPO --local-dir DIR`
echo "fake hf $@"; echo hf >> "$CALLS"
dir=""; while [ $# -gt 0 ]; do [ "$1" = --local-dir ] && dir="$2"; shift; done
mkdir -p "$dir" && echo weights > "$dir/model.safetensors"
"""
FAKE_VLLM = """#!/usr/bin/env python3
import sys, os, http.server
# also stands in for llama-server: both get --port and serve /health
open(os.environ["CALLS"], "a").write(os.path.basename(sys.argv[0]) + " " + " ".join(sys.argv[1:]) + "\\n")
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def run_boot(tmp_path, port, **extra_env):
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    (bin_ / "hf").write_text(FAKE_HF)
    (bin_ / "vllm").write_text(FAKE_VLLM)
    os.chmod(bin_ / "hf", 0o755)
    os.chmod(bin_ / "vllm", 0o755)
    (bin_ / "llama-server").write_text(FAKE_VLLM)
    os.chmod(bin_ / "llama-server", 0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "CALLS": str(tmp_path / "calls"),
           "PODCTL_SKIP_SSHD": "1", "PODCTL_HEALTH_INTERVAL": "0.05", "PODCTL_LOG": str(tmp_path / "log"), "PODCTL_PHASE_FILE": str(tmp_path / "phase"),
           "PODCTL_MODEL_REPO": "meta-models/Muse-Glimmer-30B",
           "PODCTL_MODEL_DIR": str(tmp_path / "vol/models/meta-models/Muse-Glimmer-30B"),
           "PODCTL_SERVED_NAME": "muse-glimmer", "PODCTL_ENGINE_ARGS": "--reasoning-parser muse_glimmer",
           "PODCTL_PORT": str(port), **extra_env}
    proc = subprocess.Popen(["bash", "-c", serve.serve_script()], env=env, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import time
    for _ in range(1000):
        ph = (tmp_path / "phase").read_text().strip() if (tmp_path / "phase").exists() else ""
        if ph == "ready" or ph.startswith("failed"):
            break
        time.sleep(0.02)
    os.killpg(proc.pid, 9)
    proc.wait()
    return ph


def free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_boot_script_downloads_once_then_serves(tmp_path):
    assert run_boot(tmp_path, free_port()) == "ready"
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls[0] == "hf" and calls[1].startswith("vllm serve ") and "--served-model-name muse-glimmer" in calls[1]
    assert (tmp_path / "vol/models/meta-models/Muse-Glimmer-30B/.podctl-complete").exists()
    # second "fresh pod" with the same volume: no download
    (tmp_path / "calls").unlink()
    (tmp_path / "phase").unlink()
    assert run_boot(tmp_path, free_port()) == "ready"
    assert [c.split()[0] for c in (tmp_path / "calls").read_text().splitlines()] == ["vllm"]
    assert "model already on volume" in (tmp_path / "log").read_text()


@responses.activate
def test_runpod_gpu_catalog_feeds_picker():
    responses.get(f"{API_BASE}/catalog/cpus", json={"cpus": []})
    responses.get(f"{API_BASE}/catalog/gpus", json={"gpus": [
        {"id": "NVIDIA A100 80GB PCIe", "name": "A100 80GB", "memory": 80, "price": {"secure": 1.64},
         "availability": "HIGH", "maxCount": {"secure": 8, "community": 8}},
        {"id": "NVIDIA L40S", "name": "L40S", "memory": 48, "price": {"secure": 0.86}, "availability": "LOW", "maxCount": {"secure": 1, "community": 2}}]})
    rp = RunPodProvider(CredentialResolver([EnvSource({"RUNPOD_READ_KEY": "r"})]))
    s, n = serve.pick_gpu_shape(rp, serve.PRESETS["glimmer"].vram_gb)
    assert serve.gpu_shape_id(s, n) == "gpu:NVIDIA A100 80GB PCIe"
    s, n = serve.pick_gpu_shape(rp, serve.PRESETS["glimmer-fp8"].vram_gb)
    assert serve.gpu_shape_id(s, n) == "gpu:NVIDIA L40S"
    assert rp.http_url(type("I", (), {"id": "abc"})(), 8000) == "https://abc-8000.proxy.runpod.net"
    s, n = serve.pick_gpu_shape(rp, 90)  # L40S capped at 1 in SECURE -> 2x A100 (160GB) fits instead
    assert serve.gpu_shape_id(s, n) == "gpu:NVIDIA A100 80GB PCIe:2"


def test_glimmer_abliterated_is_glimmer_with_other_weights():
    base, p = serve.PRESETS["glimmer"], serve.PRESETS["glimmer-abliterated"]
    assert p.repo == "jorkle/Muse-Glimmer-30B-Abliterated" and p.served_name == "muse-glimmer-abliterated"
    assert (p.engine, p.image, p.args, p.vram_gb, p.disk_gb) == (
        base.engine, base.image, base.args, base.vram_gb, base.disk_gb)


def test_glimmer_15_preset_is_llamacpp():
    p = serve.preset_for("glimmer-1.5")
    assert p.engine == "llama" and p.image == serve.LLAMACPP_IMAGE
    spec = serve.build_serve_spec(p, "gpu:NVIDIA L40S:2", 2, ssh_public_key="k", volumes=[("vol", "/workspace")],
                                  public=True, api_key="pk-x", hf_token=None, revision=None, max_runtime_s=None)
    d = "/workspace/models/meta-models/Muse-Glimmer-1.5-30B-GGUF"
    args = spec.env["PODCTL_ENGINE_ARGS"]
    assert spec.env["PODCTL_ENGINE"] == "llama"
    assert f"-m {d}/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" in args and "{dir}" not in args
    assert f"--model-draft {d}/dflash-" in args and "--spec-type draft-dflash" in args
    assert "--tensor-parallel-size" not in args  # vLLM-only flag
    assert spec.env["PODCTL_MODEL_FILES"].split() == list(p.files)
    assert spec.env["VLLM_API_KEY"] == "pk-x"
    # user args come last, so they override the preset's
    q = serve.preset_for("glimmer-1.5", extra_args=["-c", "32768"])
    assert q.args[-2:] == ["-c", "32768"] and q.engine == "llama"


def test_parallel_maps_per_engine():
    llama = serve.preset_for("glimmer-1.5", parallel=2)
    assert "--parallel" in llama.args and llama.args[llama.args.index("--parallel") + 1] == "2"
    vllm = serve.preset_for("glimmer", parallel=8)
    assert "--max-num-seqs" in vllm.args and vllm.args[vllm.args.index("--max-num-seqs") + 1] == "8"
    # default: the preset's own baked-in value, exactly once
    assert serve.preset_for("glimmer-1.5").args.count("--parallel") == 1
    assert serve.preset_for("glimmer-1.5").args[serve.preset_for("glimmer-1.5").args.index("--parallel") + 1] == "2"
    assert "--max-num-seqs" not in serve.preset_for("glimmer").args
    # an explicit --engine-arg still overrides --parallel (it comes later)
    overridden = serve.preset_for("glimmer-1.5", parallel=2, extra_args=["--parallel", "8"])
    assert overridden.args[-2:] == ["--parallel", "8"]
    with pytest.raises(serve.ProviderError):
        serve.preset_for("glimmer-1.5", parallel=0)


def test_long_context_profiles_inherit_glimmer_15():
    # key: (pinned shape, vram_gb, context, parallel, cache_ram MiB) -- max with
    # 4 GiB headroom: context = floor((vram - 22 GiB fixed - 4 GiB) / 31.7 KiB/token, to 8192).
    # B200 dropped; multi-GPU tiers are single pods with gpu:<id>:N, not separate nodes.
    expected = {
        "glimmer-1.5-720kctx": ("gpu:NVIDIA L40S", 48, 720896, 2, 32768),
        "glimmer-1.5-1.8Mctx": ("gpu:NVIDIA A100 80GB PCIe", 80, 1785856, 4, 65536),
        "glimmer-1.5-8.7Mctx": ("gpu:NVIDIA B300 SXM6 AC", 288, 8658944, 4, 65536),
        "glimmer-1.5-18.2Mctx": ("gpu:NVIDIA B300 SXM6 AC:2", 576, 18186240, 8, 65536),
        "glimmer-1.5-37.2Mctx": ("gpu:NVIDIA B300 SXM6 AC:4", 1152, 37240832, 8, 131072),
    }
    assert "glimmer-1.5-gigacontext" not in serve.PRESETS  # B200 dropped
    base = serve.PRESETS["glimmer-1.5"]
    assert "--kv-unified" in base.args  # explicit --parallel otherwise disables unified KV
    assert base.args[base.args.index("--cache-ram") + 1] == "32768"
    # base sizing is single-sourced: each flag exactly once
    assert base.args.count("-c") == 1 and base.args[base.args.index("-c") + 1] == "131072"
    assert (base.context, base.parallel, base.cache_ram) == (131072, 2, 32768)
    for key, (shape, vram_gb, context, parallel, cache_ram) in expected.items():
        p = serve.PRESETS[key]
        assert (p.shape, p.vram_gb) == (shape, vram_gb)
        assert p.repo == base.repo and p.engine == "llama" and p.image == base.image and p.files == base.files
        assert p.disk_gb == base.disk_gb and p.served_name == f"muse-glimmer-1.5-{key.removeprefix('glimmer-1.5-')}"
        assert "--kv-unified" in p.args  # inherited: slots share the full -c pool, not a split
        # each sizing flag exactly once, at its baked-in value (no inherited duplicate)
        assert p.args[-6:] == ["--parallel", str(parallel), "-c", str(context), "--cache-ram", str(cache_ram)]
        assert p.args.count("-c") == 1 and p.args.count("--parallel") == 1 and p.args.count("--cache-ram") == 1
        assert (p.context, p.parallel, p.cache_ram) == (context, parallel, cache_ram)
        # --context / --parallel still override the baked-in values, replacing not duplicating
        q = serve.preset_for(key, context=32768, parallel=2)
        assert q.args[-4:] == ["--parallel", "2", "-c", "32768"]
        assert q.args.count("-c") == 1 and q.args.count("--parallel") == 1


def test_resolve_shape_prefers_pinned_shape_under_auto():
    p = StubProvider([gpu("A40", 48, "0.40"), gpu("H100", 80, "2.69")])
    preset = serve.PRESETS["glimmer-1.5-720kctx"]
    assert serve.resolve_shape(p, preset, "auto") == ("gpu:NVIDIA L40S", 1)  # pinned, not cheapest fit
    assert serve.resolve_shape(p, preset, "gpu:NVIDIA H100:2") == ("gpu:NVIDIA H100:2", 2)  # explicit wins
    assert serve.resolve_shape(p, serve.PRESETS["glimmer-1.5"], "auto") == ("gpu:A40", 1)  # unpinned: auto-pick
    assert serve.resolve_shape(p, serve.PRESETS["glimmer-1.5-18.2Mctx"], "auto") == ("gpu:NVIDIA B300 SXM6 AC:2", 2)
    assert serve.resolve_shape(p, serve.PRESETS["glimmer-1.5-37.2Mctx"], "auto") == ("gpu:NVIDIA B300 SXM6 AC:4", 4)


def test_context_maps_per_engine():
    # an override replaces the baked-in -c, so each flag appears exactly once
    llama = serve.preset_for("glimmer-1.5", context=262144)
    assert llama.args[-2:] == ["-c", "262144"] and llama.args.count("-c") == 1
    vllm = serve.preset_for("glimmer", context=32768)
    assert "--max-model-len" in vllm.args and vllm.args[vllm.args.index("--max-model-len") + 1] == "32768"
    # default: preset's own -c 131072 / no vLLM flag untouched
    default = serve.preset_for("glimmer-1.5").args
    assert default.count("-c") == 1 and default[default.index("-c") + 1] == "131072"
    assert "--max-model-len" not in serve.preset_for("glimmer").args
    # an explicit --engine-arg still overrides --context (it comes later)
    overridden = serve.preset_for("glimmer-1.5", context=262144, extra_args=["-c", "32768"])
    assert overridden.args[-2:] == ["-c", "32768"]
    with pytest.raises(serve.ProviderError):
        serve.preset_for("glimmer-1.5", context=0)


def test_boot_script_llamacpp_fetches_files_over_https(tmp_path):
    import functools
    import http.server
    import threading
    repo, files = "meta-models/Muse-Glimmer-1.5-30B-GGUF", ["a.gguf", "mmproj-a.gguf"]
    hub = tmp_path / "hub" / repo / "resolve" / "main"
    hub.mkdir(parents=True)
    for f in files:
        (hub / f).write_text("gguf " + f)
    (hub / "unwanted.gguf").write_text("x")
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    handler = functools.partial(Quiet, directory=str(tmp_path / "hub"))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    vol = tmp_path / "vol/models" / repo
    env = dict(PODCTL_ENGINE="llama", PODCTL_MODEL_REPO=repo, PODCTL_MODEL_DIR=str(vol),
               PODCTL_MODEL_FILES=" ".join(files), PODCTL_SERVED_NAME="muse-glimmer-1.5",
               PODCTL_ENGINE_ARGS=f"-m {vol}/a.gguf -c 1024", VLLM_API_KEY="pk-x",
               PODCTL_HF_ENDPOINT=f"http://127.0.0.1:{srv.server_address[1]}")
    port = free_port()
    try:
        assert run_boot(tmp_path, port, **env) == "ready"
    finally:
        srv.shutdown()
    assert sorted(x.name for x in vol.iterdir()) == [".podctl-complete", *sorted(files)]
    assert (vol / "a.gguf").read_text() == "gguf a.gguf"
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls == [f"llama-server --alias muse-glimmer-1.5 --host 0.0.0.0 --port {port} "
                     f"-m {vol}/a.gguf -c 1024"]


def test_follow_boot_handles_progress_bars(monkeypatch):
    """curl/tqdm redraw one line with \\r; the follower must count lines the way
    `tail -n` does (\\n only) and keep showing the bar's latest state."""
    log = ["phase a\n", "0 14.6G 0%\r1 14.6G 1%\r2 14.6G 2%"]  # bar still running
    phase = ["downloading"]
    asked = []

    def fake_ssh(t, cmd):
        start = int(cmd.split("tail -n +")[1].split()[0])
        asked.append(start)
        text = "".join(log)
        body = "\n".join(text.split("\n")[start - 1:])
        return 0, body + "@@PHASE@@\n" + phase[0] + "\n"

    said = []
    polls = iter([
        lambda: None,
        lambda: log.__setitem__(1, log[1] + "\r50 14.6G 50%"),
        lambda: (log.__setitem__(1, log[1] + "\r100 14.6G 100%\n"), log.append("ready line\n"),
                 phase.__setitem__(0, "ready")),
    ])
    monkeypatch.setattr(serve, "_ssh_out", fake_ssh)
    monkeypatch.setattr(serve.time, "sleep", lambda s: next(polls)())
    assert serve.follow_boot(None, timeout=60, say=said.append) == "ready"
    assert said == ["  | phase a", "  | 2 14.6G 2%", "  | 50 14.6G 50%", "  | 100 14.6G 100%", "  | ready line"]
    assert asked == [1, 2, 2, 2]  # unfinished bar line is re-read until it ends, never skipped

"""Serve LLMs on GPU instances with vLLM or llama.cpp.

Flow (all on a fresh pod, driven by the pod's own entrypoint so it survives
your laptop disconnecting):

  1. start sshd (so podctl can watch / tunnel)
  2. download the model into the persistent volume, once:
       /workspace/models/<org>/<repo>/.podctl-complete marks a finished download
  3. serve it on :8000 (OpenAI-compatible API) with the preset's engine:
     ``vllm serve`` for HF checkpoints, ``llama-server`` for GGUF files

Access is private by default: reach the API through an SSH tunnel
(``podctl model tunnel``). ``--public`` also exposes 8000/http through the
provider's proxy, protected by a random API key that is kept locally in
``~/.cache/podctl/serve.json`` (0600) and passed to the pod as VLLM_API_KEY.
"""

from __future__ import annotations

import json
import os
import secrets
import shlex
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from .credentials import CredentialError, Scope
from .models import Instance, InstanceSpec, Kind, Shape
from .providers.base import Provider, ProviderError
from .workload import SSHTarget, script, ssh_bootstrap

VLLM_IMAGE = "vllm/vllm-openai:v0.28.0"
# Rolling tag: Glimmer 1.5 vision support only landed in llama.cpp master on
# 2026-12-18. Pin a server-cuda-bNNNN tag once a release carries it.
LLAMACPP_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"
PORT = 8000
MODELS_ROOT = "/workspace/models"
STATE_FILE = Path("~/.cache/podctl/serve.json").expanduser()


@dataclass(frozen=True)
class ModelPreset:
    key: str
    repo: str                    # Hugging Face repo id
    vram_gb: int                 # total GPU memory to ask for (weights + KV cache headroom)
    disk_gb: int                 # download size, roughly
    served_name: str
    args: list[str] = field(default_factory=list)  # engine args; "{dir}" expands to the model dir
    image: str = VLLM_IMAGE
    note: str = ""
    engine: str = "vllm"         # "vllm" or "llama" (llama-server)
    files: tuple[str, ...] = ()  # download only these files from the repo (default: everything)


PRESETS: dict[str, ModelPreset] = {p.key: p for p in [
    ModelPreset(
        "glimmer", "meta-models/Muse-Glimmer-30B", vram_gb=80, disk_gb=60, served_name="muse-glimmer",
        args=["--generation-config", "auto", "--enable-auto-tool-choice",
                   "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer"],
        note="Meta Muse Glimmer 30B, BF16. 1x 80GB GPU.",
    ),
    ModelPreset(
        "glimmer-fp8", "RedHatAI/Muse-Glimmer-30B-FP8-block", vram_gb=48, disk_gb=33, served_name="muse-glimmer",
        args=["--generation-config", "auto", "--enable-auto-tool-choice",
                   "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer"],
        note="Muse Glimmer 30B, FP8 (RedHat). Fits a 48GB GPU (L40S / A6000).",
    ),
    ModelPreset(
        "glimmer-1.5", "meta-models/Muse-Glimmer-1.5-30B-GGUF", vram_gb=32, disk_gb=20,
        served_name="muse-glimmer-1.5", engine="llama", image=LLAMACPP_IMAGE,
        files=("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
               "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
        # flags from Meta's GETTING_STARTED.md; sampling = Meta's recommended defaults
        args=["-m", "{dir}/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
              "--mmproj", "{dir}/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "--image-max-tokens", "4096",
              "--model-draft", "{dir}/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
              "--spec-type", "draft-dflash", "--spec-draft-n-max", "15",
              "-ngl", "999", "-ngld", "999", "-fa", "on", "--jinja", "-c", "131072",
              "--temp", "1.0", "--top-p", "0.95", "--top-k", "64"],
        note="Muse Glimmer 1.5 30B, Q4_K GGUF + vision + DFlash drafter, llama.cpp, 128k ctx.",
    ),
    ModelPreset(
        "glm-5.2-fp8", "zai-org/GLM-5.2-FP8", vram_gb=1100, disk_gb=760, served_name="glm-5.2",
        args=["--kv-cache-dtype", "fp8", "--enable-auto-tool-choice",
                   "--tool-call-parser", "glm47", "--reasoning-parser", "glm45"],
        note="GLM-5.2 744B-A40B FP8. 8x H200/B200 class; ~760GB on the volume.",
    ),
]}


def preset_for(name: str, *, vram_gb: int | None = None, extra_args: list[str] | None = None,
               parallel: int | None = None, context: int | None = None) -> ModelPreset:
    """A preset key, or ``hf:<org>/<repo>`` for anything else vLLM can serve.

    Extra args go to the preset's engine (vLLM or llama-server) after the
    preset's own, so repeating a flag such as ``-c`` overrides it.
    ``parallel`` is concurrent sequences (``--parallel`` for llama-server,
    ``--max-num-seqs`` for vLLM); slots share one GPU and one KV cache, so
    cranking it up causes preemption/recompute thrash rather than speed.
    ``context`` is the context/KV-pool ceiling (``-c`` for llama-server,
    ``--max-model-len`` for vLLM); larger pools fit more concurrent long
    contexts, at the cost of VRAM. Both are inserted before ``extra_args``
    so an explicit engine arg still wins."""
    if name in PRESETS:
        p = PRESETS[name]
    elif name.startswith("hf:"):
        repo = name[3:]
        if vram_gb is None:
            raise ProviderError("custom models need --vram (total GPU GB to request)")
        p = ModelPreset(name, repo, vram_gb=vram_gb, disk_gb=0, served_name=repo.split("/")[-1].lower())
    else:
        raise ProviderError(f"unknown model {name!r}; presets: {', '.join(PRESETS)}, or hf:<org>/<repo>")
    args = list(p.args)
    if parallel is not None:
        if parallel < 1:
            raise ProviderError("--parallel must be >= 1")
        args += ["--parallel", str(parallel)] if p.engine == "llama" else ["--max-num-seqs", str(parallel)]
    if context is not None:
        if context < 1:
            raise ProviderError("--context must be >= 1")
        args += ["-c", str(context)] if p.engine == "llama" else ["--max-model-len", str(context)]
    if vram_gb or extra_args or parallel is not None or context is not None:
        from dataclasses import replace
        p = replace(p, vram_gb=vram_gb or p.vram_gb, args=[*args, *(extra_args or [])])
    return p


# --------------------------------------------------------------- shapes ----
def pick_gpu_shape(provider: Provider, vram_gb: int, max_price: Decimal | None = None) -> tuple[Shape, int]:
    """Fewest GPUs (1/2/4/8) with enough total memory, then cheapest. Fewer GPUs
    means less tensor-parallel overhead and fewer things to go wrong; pass an
    explicit --shape to override."""
    cands: list[tuple[int, Decimal, Shape]] = []
    for s in provider.list_shapes(Kind.GPU):
        if s.available is False or not s.gpu_memory_gb or s.price_per_hr is None:
            continue
        max_count = int(s.extra.get("max_count") or 8)
        n = next((n for n in (1, 2, 4, 8) if n <= max_count and s.gpu_memory_gb * n >= vram_gb), None)
        if n is None:
            continue
        price = s.price_per_hr * n
        if max_price is None or price <= max_price:
            cands.append((n, price, s))
    if not cands:
        raise ProviderError(f"no available GPU shape with >= {vram_gb} GB total"
                            + (f" under ${max_price}/hr" if max_price is not None else ""))
    n, _, s = min(cands, key=lambda c: (c[0], c[1]))
    return s, n


def gpu_shape_id(shape: Shape, count: int) -> str:
    return shape.id if count == 1 else f"{shape.id}:{count}"


# ---------------------------------------------------------- boot script ----
def serve_script() -> str:
    """Pod entrypoint: scripts/serve.sh with the sshd bootstrap inlined as a variable."""
    return f"PODCTL_SSH_BOOTSTRAP={shlex.quote(ssh_bootstrap())}\n{script('serve.sh')}"


def build_serve_spec(
    preset: ModelPreset, shape_id: str, gpu_count: int, *, ssh_public_key: str, volumes: list[tuple[str, str]],
    public: bool, api_key: str | None, hf_token: str | None, revision: str | None,
    max_runtime_s: int | None, name: str | None = None,
) -> InstanceSpec:
    model_dir = f"{MODELS_ROOT}/{preset.repo}"
    args = [a.replace("{dir}", model_dir) for a in preset.args]
    # llama-server spreads layers over all visible GPUs by itself
    if preset.engine == "vllm" and gpu_count > 1 and "--tensor-parallel-size" not in args:
        args += ["--tensor-parallel-size", str(gpu_count)]
    env = {
        "PODCTL_MODEL_REPO": preset.repo,
        "PODCTL_MODEL_DIR": model_dir,
        "PODCTL_SERVED_NAME": preset.served_name,
        "PODCTL_ENGINE": preset.engine,
        "PODCTL_ENGINE_ARGS": shlex.join(args),
        "PODCTL_PORT": str(PORT),
        "PODCTL_WORKDIR": "/workspace/job",
        "HF_HOME": "/workspace/.cache/huggingface",
    }
    if preset.files:
        env["PODCTL_MODEL_FILES"] = " ".join(preset.files)
    if revision:
        env["PODCTL_MODEL_REVISION"] = revision
    if hf_token:
        env["HF_TOKEN"] = hf_token
    if api_key:
        env["VLLM_API_KEY"] = api_key  # engines read it from env; keeps it off the command line
    disk = 50 if volumes else 50 + preset.disk_gb  # no volume: model lands on container disk
    return InstanceSpec(
        shape=shape_id, image=preset.image, name=name or f"podctl-{preset.key}", disk_gb=disk, env=env,
        ports=["22/tcp"] + ([f"{PORT}/http"] if public else []),
        start_cmd=["bash", "-c", serve_script()], ssh_public_key=ssh_public_key,
        volumes=volumes, max_runtime_s=max_runtime_s,
    )


def hf_token(provider: Provider) -> str | None:
    if t := os.environ.get("HF_TOKEN"):
        return t
    try:
        return provider._resolver.get("huggingface", Scope.READ).reveal()
    except CredentialError:
        return None


def new_api_key() -> str:
    return "pk-" + secrets.token_urlsafe(32)


# ------------------------------------------------------------ local state --
def _load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def remember(instance_id: str, **info) -> None:
    st = _load_state()
    st[instance_id] = info
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(STATE_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(st, f, indent=2)


def recall(instance_id: str) -> dict:
    return _load_state().get(instance_id, {})


# ---------------------------------------------------------- following ----
def _ssh_out(t: SSHTarget, cmd: str) -> tuple[int, str]:
    r = subprocess.run(t.base_args() + [cmd], capture_output=True, text=True)
    return r.returncode, r.stdout


def phase(t: SSHTarget) -> str:
    rc, out = _ssh_out(t, "cat /run/podctl-phase 2>/dev/null || echo booting")
    return out.strip() if rc == 0 else "unreachable"


def _latest_redraw(line: str) -> str:
    """What a terminal would show for a line that was redrawn with \\r."""
    return next((seg for seg in reversed(line.split("\r")) if seg.strip()), "")


def follow_boot(t: SSHTarget, *, timeout: float, say: Callable[[str], None], interval: float = 10) -> str:
    """Stream new log lines until phase is ready/failed. Returns the final phase."""
    seen = 0             # complete (\n-terminated) lines already shown; tail -n counts the same way
    last_partial = None  # progress bars (curl, hf/tqdm) redraw one unfinished line with \r
    deadline = time.monotonic() + timeout
    while True:
        rc, out = _ssh_out(t, f"tail -n +{seen + 1} /var/log/podctl-serve.log 2>/dev/null; "
                              f"echo '@@PHASE@@'; cat /run/podctl-phase 2>/dev/null")
        if rc == 0 and "@@PHASE@@" in out:
            logpart, ph = out.split("@@PHASE@@\n", 1) if "@@PHASE@@\n" in out else (out, "")
            # split on \n only: str.splitlines() also splits on \r, which overcounts and
            # makes the next tail skip past real lines
            lines = logpart.split("\n")
            partial = _latest_redraw(lines.pop())  # unfinished last line; re-read next poll
            seen += len(lines)
            shown = [x for x in map(_latest_redraw, lines) if x]
            if partial and partial != last_partial:
                shown.append(partial)
            last_partial = partial
            for ln in shown[-20:]:  # engines are chatty; don't flood
                say("  | " + ln[:200])
            ph = ph.strip()
            if ph == "ready" or ph.startswith("failed"):
                return ph
        if time.monotonic() > deadline:
            return "timeout"
        time.sleep(interval)


def ask(t: SSHTarget, served_name: str, prompt: str, *, api_key: str | None, max_tokens: int = 512) -> str:
    """One chat completion, via curl on the pod itself (no tunnel needed)."""
    body = json.dumps({"model": served_name, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": prompt}]})
    auth = '-H "Authorization: Bearer $VLLM_API_KEY"' if api_key else ""
    # key is read from the pod's own env, so it never travels on our command line
    cmd = (f"curl -sS --max-time 600 http://127.0.0.1:{PORT}/v1/chat/completions "
           f"-H 'Content-Type: application/json' {auth} -d @-")
    if api_key:
        cmd = f"VLLM_API_KEY=$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^VLLM_API_KEY=//p'); {cmd}"
    r = subprocess.run(t.base_args() + [cmd], input=body, capture_output=True, text=True)
    if r.returncode != 0:
        raise ProviderError(f"request failed: {r.stderr.strip()[-300:]}")
    try:
        msg = json.loads(r.stdout)["choices"][0]["message"]
    except (ValueError, KeyError, IndexError):
        raise ProviderError(f"unexpected response: {r.stdout[:500]}") from None
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    return (f"[reasoning]\n{reasoning}\n[answer]\n" if reasoning else "") + (msg.get("content") or "")


def public_url(provider: Provider, inst: Instance) -> str | None:
    f = getattr(provider, "http_url", None)
    return f(inst, PORT) if f else None

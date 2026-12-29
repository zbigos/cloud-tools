"""The pod that serves a model: its environment, its entrypoint, its API key.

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

import os
import secrets
import shlex

from ..credentials import CredentialError, Scope
from ..models import Instance, InstanceSpec
from ..pod_scripts import script, ssh_bootstrap
from ..providers.base import Provider
from .presets import ModelPreset

PORT = 8000
MODELS_ROOT = "/workspace/models"


def serve_script() -> str:
    """Pod entrypoint: scripts/serve.sh with the sshd bootstrap inlined as a variable."""
    return f"PODCTL_SSH_BOOTSTRAP={shlex.quote(ssh_bootstrap())}\n{script('serve.sh')}"


def build_serve_spec(
    preset: ModelPreset, shape_id: str, gpu_count: int, *, ssh_public_key: str, volumes: list[tuple[str, str]],
    public: bool, api_key: str | None, hf_token: str | None, revision: str | None,
    max_runtime_s: int | None, name: str | None = None,
) -> InstanceSpec:
    """The pod for ``preset``. The boot script is configured only through the environment set here.

    Without ``volumes`` the model lands on the pod's disk, which gets the preset's ``disk_gb`` on top
    of 50 GB (that is 0 for ``hf:`` models). ``public`` exposes the port through the provider's
    proxy, so pass an ``api_key`` with it.
    """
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
    """The Hugging Face token for gated models: ``HF_TOKEN``, else the ``huggingface`` read key; None if neither."""
    if t := os.environ.get("HF_TOKEN"):
        return t
    try:
        return provider._resolver.get("huggingface", Scope.READ).reveal()
    except CredentialError:
        return None


def new_api_key() -> str:
    """A random key. Save it with ``state.remember``: nothing else on this machine knows it."""
    return "pk-" + secrets.token_urlsafe(32)


def public_url(provider: Provider, inst: Instance) -> str | None:
    """Address of the port on the provider's HTTPS proxy, or None if the provider has none."""
    f = getattr(provider, "http_url", None)
    return f(inst, PORT) if f else None

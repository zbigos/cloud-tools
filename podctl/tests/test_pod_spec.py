"""The pod that `model up` asks for: environment, engine arguments, ports, disk."""

from podctl.credentials import CredentialResolver, EnvSource
from podctl.providers.runpod import RunPodProvider
from podctl.serving.pod_spec import build_serve_spec
from podctl.serving.presets import LLAMACPP_IMAGE, VLLM_IMAGE, preset_for


def test_serve_spec_and_runpod_body() -> None:
    preset = preset_for("glm-5.2-fp8")
    spec = build_serve_spec(preset, "gpu:NVIDIA H200:8", 8, ssh_public_key="ssh-ed25519 K",
                                  volumes=[("vol", "/workspace")], public=True, api_key="pk-x",
                                  hf_token=None, revision=None, max_runtime_s=3600)
    assert "--tensor-parallel-size 8" in spec.env["PODCTL_ENGINE_ARGS"]
    assert spec.env["PODCTL_MODEL_DIR"] == "/workspace/models/zai-org/GLM-5.2-FP8"
    assert spec.env["VLLM_API_KEY"] == "pk-x" and "HF_TOKEN" not in spec.env
    assert "8000/http" in spec.ports
    rp = RunPodProvider(CredentialResolver([EnvSource({"RUNPOD_READ_KEY": "r"})]))
    body = rp.build_create_body(spec)
    assert body["gpu"] == {"id": "NVIDIA H200", "count": 8}
    assert body["image"] == VLLM_IMAGE and body["entrypoint"][:2] == ["bash", "-c"]
    assert "vllm serve" in body["entrypoint"][2]
    private = build_serve_spec(preset_for("glimmer"), "gpu:A100", 1, ssh_public_key="k", volumes=[],
                                     public=False, api_key=None, hf_token="hf_x", revision="abc", max_runtime_s=None)
    assert private.ports == ["22/tcp"] and private.disk_gb == 110 and private.env["HF_TOKEN"] == "hf_x"
    assert "--tensor-parallel-size" not in private.env["PODCTL_ENGINE_ARGS"]


def test_glimmer_15_preset_is_llamacpp() -> None:
    p = preset_for("glimmer-1.5")
    assert p.engine == "llama" and p.image == LLAMACPP_IMAGE
    spec = build_serve_spec(p, "gpu:NVIDIA L40S:2", 2, ssh_public_key="k", volumes=[("vol", "/workspace")],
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
    q = preset_for("glimmer-1.5", extra_args=["-c", "32768"])
    assert q.args[-2:] == ["-c", "32768"] and q.engine == "llama"

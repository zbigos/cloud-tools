"""Model presets: what each one expands to, and overriding its sizing."""

import pytest

from podctl.providers.base import ProviderError
from podctl.serving.presets import PRESETS, preset_for


def test_custom_model_needs_vram() -> None:
    with pytest.raises(Exception, match="--vram"):
        preset_for("hf:org/model")
    p = preset_for("hf:Qwen/Qwen3-8B", vram_gb=24, extra_args=["--max-model-len", "8192"])
    assert p.repo == "Qwen/Qwen3-8B" and p.args == ["--max-model-len", "8192"]


def test_parallel_maps_per_engine() -> None:
    llama = preset_for("glimmer-1.5", parallel=2)
    assert "--parallel" in llama.args and llama.args[llama.args.index("--parallel") + 1] == "2"
    vllm = preset_for("glimmer", parallel=8)
    assert "--max-num-seqs" in vllm.args and vllm.args[vllm.args.index("--max-num-seqs") + 1] == "8"
    # default: the preset's own baked-in value, exactly once
    assert preset_for("glimmer-1.5").args.count("--parallel") == 1
    assert preset_for("glimmer-1.5").args[preset_for("glimmer-1.5").args.index("--parallel") + 1] == "2"
    assert "--max-num-seqs" not in preset_for("glimmer").args
    # an explicit --engine-arg still overrides --parallel (it comes later)
    overridden = preset_for("glimmer-1.5", parallel=2, extra_args=["--parallel", "8"])
    assert overridden.args[-2:] == ["--parallel", "8"]
    with pytest.raises(ProviderError):
        preset_for("glimmer-1.5", parallel=0)


def test_context_maps_per_engine() -> None:
    # an override replaces the baked-in -c, so each flag appears exactly once
    llama = preset_for("glimmer-1.5", context=262144)
    assert llama.args[-2:] == ["-c", "262144"] and llama.args.count("-c") == 1
    vllm = preset_for("glimmer", context=32768)
    assert "--max-model-len" in vllm.args and vllm.args[vllm.args.index("--max-model-len") + 1] == "32768"
    # default: preset's own -c 131072 / no vLLM flag untouched
    default = preset_for("glimmer-1.5").args
    assert default.count("-c") == 1 and default[default.index("-c") + 1] == "131072"
    assert "--max-model-len" not in preset_for("glimmer").args
    # an explicit --engine-arg still overrides --context (it comes later)
    overridden = preset_for("glimmer-1.5", context=262144, extra_args=["-c", "32768"])
    assert overridden.args[-2:] == ["-c", "32768"]
    with pytest.raises(ProviderError):
        preset_for("glimmer-1.5", context=0)


def test_long_context_profiles_inherit_glimmer_15() -> None:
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
    assert "glimmer-1.5-gigacontext" not in PRESETS  # B200 dropped
    base = PRESETS["glimmer-1.5"]
    assert "--kv-unified" in base.args  # explicit --parallel otherwise disables unified KV
    assert base.args[base.args.index("--cache-ram") + 1] == "32768"
    # base sizing is single-sourced: each flag exactly once
    assert base.args.count("-c") == 1 and base.args[base.args.index("-c") + 1] == "131072"
    assert (base.context, base.parallel, base.cache_ram) == (131072, 2, 32768)
    for key, (shape, vram_gb, context, parallel, cache_ram) in expected.items():
        p = PRESETS[key]
        assert (p.shape, p.vram_gb) == (shape, vram_gb)
        assert p.repo == base.repo and p.engine == "llama" and p.image == base.image and p.files == base.files
        assert p.disk_gb == base.disk_gb and p.served_name == f"muse-glimmer-1.5-{key.removeprefix('glimmer-1.5-')}"
        assert "--kv-unified" in p.args  # inherited: slots share the full -c pool, not a split
        # each sizing flag exactly once, at its baked-in value (no inherited duplicate)
        assert p.args[-6:] == ["--parallel", str(parallel), "-c", str(context), "--cache-ram", str(cache_ram)]
        assert p.args.count("-c") == 1 and p.args.count("--parallel") == 1 and p.args.count("--cache-ram") == 1
        assert (p.context, p.parallel, p.cache_ram) == (context, parallel, cache_ram)
        # --context / --parallel still override the baked-in values, replacing not duplicating
        q = preset_for(key, context=32768, parallel=2)
        assert q.args[-4:] == ["--parallel", "2", "-c", "32768"]
        assert q.args.count("-c") == 1 and q.args.count("--parallel") == 1

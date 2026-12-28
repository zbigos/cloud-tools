"""Presets for jorkle/Muse-Glimmer-30B-Abliterated: vLLM weights and long-context GGUF tiers."""

from __future__ import annotations

import pytest

from podctl import serve

TRAINED_CONTEXT = 131072  # max_position_embeddings of Muse Glimmer 1.0; llama.cpp caps each slot to it


def test_vllm_preset_is_glimmer_with_other_weights() -> None:
    base, p = serve.PRESETS["glimmer"], serve.PRESETS["glimmer-abliterated"]
    assert p.repo == "jorkle/Muse-Glimmer-30B-Abliterated" and p.served_name == "muse-glimmer-abliterated"
    assert (p.engine, p.image, p.args, p.vram_gb, p.disk_gb) == (
        base.engine, base.image, base.args, base.vram_gb, base.disk_gb)


@pytest.mark.parametrize("tier", ["720kctx", "1.8Mctx"])
def test_long_context_tier_matches_glimmer_15(tier: str) -> None:
    ref, p = serve.PRESETS[f"glimmer-1.5-{tier}"], serve.PRESETS[f"glimmer-abliterated-{tier}"]
    assert (p.engine, p.image, p.shape, p.vram_gb, p.context, p.cache_ram) == (
        ref.engine, ref.image, ref.shape, ref.vram_gb, ref.context, ref.cache_ram)
    assert p.served_name == f"muse-glimmer-abliterated-{tier}"
    assert "--kv-unified" in p.args
    # as many slots as fit at full length: fewer would leave part of the pool unreachable
    assert p.context is not None and p.parallel == p.context // TRAINED_CONTEXT
    assert p.args[-6:] == ["--parallel", str(p.parallel), "-c", str(p.context), "--cache-ram", str(p.cache_ram)]
    # every file the engine opens is downloaded, and nothing is left over from Glimmer 1.5
    assert {a.removeprefix("{dir}/") for a in p.args if a.startswith("{dir}/")} == set(p.files)
    assert not any("1.5" in a or "draft" in a for a in p.args)

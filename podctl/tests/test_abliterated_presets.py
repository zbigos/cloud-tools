"""glimmer-1.5-abliterated tiers must stay identical to glimmer-1.5 apart from the weights."""

from __future__ import annotations

import pytest

from podctl.serving.presets import PRESETS

META_MODEL = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
ABLITERATED_MODEL = "Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf"


@pytest.mark.parametrize("tier", ["", "-720kctx", "-1.8Mctx"])
def test_tier_is_glimmer_15_with_other_weights(tier: str) -> None:
    ref, p = PRESETS[f"glimmer-1.5{tier}"], PRESETS[f"glimmer-1.5-abliterated{tier}"]
    assert p.repo == "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF"
    assert p.served_name == f"muse-glimmer-1.5-abliterated{tier}"
    assert (p.engine, p.image, p.shape, p.vram_gb, p.disk_gb, p.context, p.parallel, p.cache_ram) == (
        ref.engine, ref.image, ref.shape, ref.vram_gb, ref.disk_gb, ref.context, ref.parallel, ref.cache_ram)
    swap = {META_MODEL: ABLITERATED_MODEL, f"{{dir}}/{META_MODEL}": f"{{dir}}/{ABLITERATED_MODEL}"}
    assert p.args == [swap.get(a, a) for a in ref.args]
    assert p.files == tuple(swap.get(f, f) for f in ref.files)

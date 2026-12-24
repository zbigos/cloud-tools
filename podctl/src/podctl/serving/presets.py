"""The models ``podctl model up`` knows, from ``presets.json``, and ``hf:<org>/<repo>`` for the rest."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..providers.base import ProviderError

VLLM_IMAGE = "vllm/vllm-openai:v0.28.0"
# Rolling tag: Glimmer 1.5 vision support only landed in llama.cpp master on
# 2026-12-18. Pin a server-cuda-bNNNN tag once a release carries it.
LLAMACPP_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"


@dataclass(frozen=True)
class ModelPreset:
    """What to download, which engine serves it with which arguments, and how much GPU it needs."""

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
    shape: str | None = None     # pinned GPU shape, e.g. "gpu:NVIDIA L40S[:2]"; None = pick with --shape auto
    context: int | None = None   # baked into args as -c / --max-model-len; kept so children can inherit it
    parallel: int | None = None  # baked into args as --parallel / --max-num-seqs
    cache_ram: int | None = None  # llama only; baked into args as --cache-ram (MiB)


# Presets live in presets.json (package data), not in code: edit that file to add a
# profile. A preset may "extends" another key and override only what differs
# (vram_gb, served_name, shape, context, parallel, cache_ram, ...); context,
# parallel and cache_ram are single-sourced structured fields, baked into args
# exactly once (see _apply_context_parallel).
_PRESET_FIELDS = {"key", "repo", "vram_gb", "disk_gb", "served_name", "args", "image",
                  "note", "engine", "files", "shape", "extends", "context", "parallel", "cache_ram"}


def _strip_flag(args: list[str], flag: str) -> list[str]:
    """Drop every occurrence of ``flag`` (``--flag value`` and ``--flag=value`` forms)."""
    out: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == flag:
            i += 2  # flag and its value
        elif tok.startswith(f"{flag}="):
            i += 1
        else:
            out.append(tok)
            i += 1
    return out


def _apply_context_parallel(args: list[str], engine: str, parallel: int | None, context: int | None) -> list[str]:
    """Replace any baked-in --parallel/--context flag with the given values.

    Each flag appears exactly once afterwards: a preset's own sizing (from its
    ``parallel``/``context`` fields) is replaced, not duplicated, by an
    explicit override. ``extra_args`` still come later and can override again."""
    if parallel is not None:
        if parallel < 1:
            raise ProviderError("--parallel must be >= 1")
        flag = "--parallel" if engine == "llama" else "--max-num-seqs"
        args = _strip_flag(args, flag) + [flag, str(parallel)]
    if context is not None:
        if context < 1:
            raise ProviderError("--context must be >= 1")
        flag = "-c" if engine == "llama" else "--max-model-len"
        args = _strip_flag(args, flag) + [flag, str(context)]
    return args


def _load_presets() -> dict[str, ModelPreset]:
    """All presets with ``extends`` resolved. Raises ProviderError if anything in the file is
    wrong: an unknown or missing field, a duplicate key, a cycle."""
    from importlib.resources import files
    try:
        raw = json.loads(files("podctl.serving").joinpath("presets.json").read_text())
        entries = raw["presets"]
    except (OSError, ValueError, KeyError) as e:
        raise ProviderError(f"cannot load presets.json: {e}") from e
    by_key: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("key"):
            raise ProviderError(f"bad preset entry in presets.json: {entry!r}")
        unknown = set(entry) - _PRESET_FIELDS
        if unknown:
            raise ProviderError(f"preset {entry['key']!r}: unknown field(s) {sorted(unknown)}")
        if entry["key"] in by_key:
            raise ProviderError(f"duplicate preset {entry['key']!r} in presets.json")
        by_key[entry["key"]] = entry

    resolved: dict[str, ModelPreset] = {}

    def resolve(key: str, chain: tuple[str, ...] = ()) -> ModelPreset:
        if key in resolved:
            return resolved[key]
        if key in chain:
            raise ProviderError(f"preset extends cycle: {' -> '.join((*chain, key))}")
        entry = by_key.get(key)
        if entry is None:
            raise ProviderError(f"preset {key!r} extends unknown preset {key!r}")
        if "extends" in entry:
            base = resolve(entry["extends"], (*chain, key))
            # context/parallel/cache_ram are inherited too: a child that omits
            # one keeps the parent's instead of silently dropping it.
            merged: dict[str, Any] = {f: getattr(base, f) for f in
                            ("repo", "vram_gb", "disk_gb", "served_name", "args", "image",
                             "note", "engine", "files", "shape",
                             "context", "parallel", "cache_ram")}
            merged.update({k: v for k, v in entry.items() if k not in ("key", "extends")})
            if merged.get("args") is base.args:
                merged["args"] = list(base.args)
        else:
            merged = {k: v for k, v in entry.items() if k != "key"}
        if merged.get("engine", "vllm") not in ("vllm", "llama"):
            raise ProviderError(f"preset {key!r}: engine must be 'vllm' or 'llama'")
        for req in ("repo", "vram_gb", "disk_gb", "served_name"):
            if merged.get(req) is None:
                raise ProviderError(f"preset {key!r}: missing required field {req!r}")
        context = merged.pop("context", None)
        parallel = merged.pop("parallel", None)
        cache_ram = merged.pop("cache_ram", None)
        args = _apply_context_parallel(list(merged.get("args", [])),
                                       merged.get("engine", "vllm"),
                                       parallel=parallel, context=context)
        if cache_ram is not None:  # llama only; MiB of host RAM for prompt cache
            if merged.get("engine") != "llama" or not isinstance(cache_ram, int) or cache_ram < 0:
                raise ProviderError(f"preset {key!r}: cache_ram must be a non-negative int (llama only)")
            args = _strip_flag(args, "--cache-ram") + ["--cache-ram", str(cache_ram)]
        preset = ModelPreset(key=key, args=args, files=tuple(merged.get("files", ())),
                             image=merged.get("image", VLLM_IMAGE),
                             context=context, parallel=parallel, cache_ram=cache_ram,
                             **{k: v for k, v in merged.items()
                                if k in ("repo", "vram_gb", "disk_gb", "served_name", "note", "engine", "shape")})
        resolved[key] = preset
        return preset

    for key in by_key:
        resolve(key)
    return resolved


PRESETS: dict[str, ModelPreset] = _load_presets()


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
    args = _apply_context_parallel(list(p.args), p.engine, parallel, context)
    if vram_gb or extra_args or parallel is not None or context is not None:
        from dataclasses import replace
        p = replace(p, vram_gb=vram_gb or p.vram_gb, args=[*args, *(extra_args or [])])
    return p

"""Context size and parallelism as an engine will see them.

Read back from the final argument list, because ``--engine-arg=-c`` and the like
come after the preset's own flags and win over them.
"""

from __future__ import annotations

_FLAGS: dict[str, dict[str, tuple[str, ...]]] = {
    "llama": {"context": ("-c", "--ctx-size"), "parallel": ("-np", "--parallel")},
    "vllm": {"context": ("--max-model-len",), "parallel": ("--max-num-seqs",)},
}


def _last_value(args: list[str], flags: tuple[str, ...]) -> int | None:
    """The value of the last of ``flags`` in ``args``; None if there is none, or it is 0 or not a number."""
    value = None
    for i, arg in enumerate(args):
        name, eq, inline = arg.partition("=")
        if name in flags:
            value = inline if eq else (args[i + 1] if i + 1 < len(args) else None)
    try:
        return int(value or 0) or None  # 0 and "32k" style values: let the server tell
    except ValueError:
        return None


def configured(engine: str, args: list[str]) -> dict[str, str | int | None]:
    """``{"engine", "context", "parallel"}``; None for what the engine decides itself."""
    return {"engine": engine, **{key: _last_value(args, flags) for key, flags in _FLAGS[engine].items()}}

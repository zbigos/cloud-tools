"""Prompt templates for the cookbook pipeline stages.

Templates live in ``prompts/*.md`` (ported from the handoff bundle,
rules verbatim; only the paths change to the sandbox layout). They use
``{name}`` placeholders filled by simple string replacement -- never
``str.format``, because the prompts contain literal JSON examples.
"""

from __future__ import annotations

from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"

# Sandbox layout every stage prompt refers to. The driver stages prep
# outputs and stage inputs into these paths; the prepare hook mounts
# the original scan read-only at SCAN_PATH.
WORK_DIR = "/workspace/work/{stem}"
OUT_DIR = "/workspace/out"
TOOLKIT_DIR = "/toolkit"
SCAN_PATH = "/scan/{stem}.png"


def load_prompt(name: str) -> str:
    """Raw template text for ``prompts/<name>_prompt.md``."""
    return (PROMPT_DIR / f"{name}_prompt.md").read_text(encoding="utf-8")


def render_prompt(name: str, **subs: str) -> str:
    """Template with ``{key}`` placeholders replaced from ``subs``.

    Raises KeyError for any ``{key}`` left unfilled, so a stage never
    runs with a literal placeholder in its prompt.
    """
    text = load_prompt(name)
    for key, value in subs.items():
        text = text.replace("{" + key + "}", value)
    leftover = {token[1:-1] for token in _braced_tokens(text)
                if token[1:-1].isidentifier()}
    if leftover:
        raise KeyError(f"prompt {name!r} has unfilled placeholders: {sorted(leftover)}")
    return text


def _braced_tokens(text: str):
    """Yield ``{...}`` substrings (single level, no nesting)."""
    start = -1
    for i, ch in enumerate(text):
        if ch == "{" and start < 0:
            start = i
        elif ch == "}" and start >= 0:
            yield text[start:i + 1]
            start = -1

"""Prompt templates for the cookbook pipeline stages.

The originals (variant "a") live in ``prompts/*.md`` (ported from the handoff
bundle, rules verbatim; only the paths change to the sandbox layout). Another
variant is a full set with the same names and placeholders in
``prompts/<variant>/``. Templates use ``{name}`` placeholders filled by simple string replacement -- never
``str.format``, because the prompts contain literal JSON examples.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from ..ml import PROMPT_VARIANTS

PROMPT_DIR = Path(__file__).parent / "prompts"

# Sandbox layout every stage prompt refers to. The driver stages prep
# outputs and stage inputs into these paths; the prepare hook mounts
# the original scan read-only at SCAN_PATH.
WORK_DIR = "/workspace/work/{stem}"
OUT_DIR = "/workspace/out"
TOOLKIT_DIR = "/toolkit"
SCAN_PATH = "/scan/{stem}.png"


def load_prompt(name: str, variant: str = "a") -> str:
    """Raw template text for one stage in one variant."""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"prompt variant must be one of {PROMPT_VARIANTS}, got {variant!r}")
    folder = PROMPT_DIR if variant == "a" else PROMPT_DIR / variant
    return (folder / f"{name}_prompt.md").read_text(encoding="utf-8")


def workspace_path(rel: str, variant: str = "a") -> str:
    """A workspace path as the variant's prompts spell it.

    The runtime refuses absolute paths, so "b" names files the way its tools
    accept them. "a" keeps the ``/workspace/`` form it has always had.
    """
    return f"/workspace/{rel}" if variant == "a" else rel


# One-line doc per tool, used to render the `{tools}` placeholder from
# the stage's actual allowed_tools -- a prompt that lists tools the job
# does not have teaches the agent to waste turns attempting them.
TOOL_DOCS: dict[str, str] = {
    "read_image": "view an image in the 10-slot pool (slot + comment)",
    "evict_image": "evict pooled images, in one batch call",
    "read_file": "read a text file (start_line/max_lines paging)",
    "write_file": "write a file (overwrite, or append to extend)",
    "crop": "1:1 deskewed crop: {\"band\": N}, {\"line\": K}, coords, or batched specs",
    "validate": "structural check of a transcription JSON (read the file back first)",
    "find_uncertain": "list uncertain words in a transcription JSON with indices",
    "make_view": "secondary double-check view (binarize|invert|contrast)",
    "report_status": "report progress at phase boundaries",
    "send_message": "message the operator",
    "read_trace": "read another agent job's trace from the database (overview/spans)",
    "exec": "run a shell command in the sandbox",
    "spawn_cpu_job": "spawn a CPU job",
    "spawn_ml_job": "spawn a child ML job",
    "job_status": "status of a spawned job",
}


def render_tool_list(tools: Iterable[str], variant: str = "a") -> str:
    """The `{tools}` block: exactly the tools this stage may use.

    The system prompt already documents them, so "b" only names them."""
    names = [t for t in tools if t in TOOL_DOCS]
    unknown = [t for t in tools if t not in TOOL_DOCS]
    if unknown:
        raise KeyError(f"no tool doc for: {unknown}")
    if variant != "a":
        return f"Tools for this job: {', '.join(names)}."
    lines = [f"Your allowed tools are exactly: {', '.join(names)}.",
             "Do not attempt any other tool -- it will be rejected."]
    for name in names:
        lines.append(f"- {name}: {TOOL_DOCS[name]}")
    return "\n".join(lines)


def render_prompt(name: str, variant: str = "a", **subs: str) -> str:
    """Template with ``{key}`` placeholders replaced from ``subs``.

    Raises KeyError for any ``{key}`` left unfilled, so a stage never
    runs with a literal placeholder in its prompt.
    """
    text = load_prompt(name, variant)
    for key, value in subs.items():
        text = text.replace("{" + key + "}", value)
    leftover = placeholders(text)
    if leftover:
        raise KeyError(f"prompt {name!r} has unfilled placeholders: {sorted(leftover)}")
    return text


def stage_prompt(variant: str, name: str, tools: Iterable[str], **subs: str) -> str:
    """A stage prompt in the run's variant, with its tool list filled in."""
    return render_prompt(name, variant, tools=render_tool_list(tools, variant), **subs)


def placeholders(text: str) -> set[str]:
    """Names of the ``{name}`` placeholders in ``text``, also inside JSON examples."""
    return set(re.findall(r"\{([A-Za-z_]\w*)\}", text))

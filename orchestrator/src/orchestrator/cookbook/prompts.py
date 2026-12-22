"""Prompt templates for the cookbook pipeline stages.

Templates live in ``prompts/*.md`` (ported from the handoff bundle,
rules verbatim; only the paths change to the sandbox layout). They use
``{name}`` placeholders filled by simple string replacement -- never
``str.format``, because the prompts contain literal JSON examples.
"""

from __future__ import annotations

from collections.abc import Iterable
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


def render_tool_list(tools: Iterable[str]) -> str:
    """The `{tools}` block: exactly the tools this stage may use."""
    names = [t for t in tools if t in TOOL_DOCS]
    unknown = [t for t in tools if t not in TOOL_DOCS]
    if unknown:
        raise KeyError(f"no tool doc for: {unknown}")
    lines = [f"Your allowed tools are exactly: {', '.join(names)}.",
             "Do not attempt any other tool -- it will be rejected."]
    for name in names:
        lines.append(f"- {name}: {TOOL_DOCS[name]}")
    return "\n".join(lines)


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

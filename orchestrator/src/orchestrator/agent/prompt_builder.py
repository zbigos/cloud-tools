"""Builds the system prompt of a job: the text around the tools, and the docs of its tools.

Only tools the job may use are listed. A prompt that lists tools which are then refused
teaches agents to waste turns on them. The text here is variant "a"; the others are files
in ``system_prompts/``.
"""

from __future__ import annotations

from collections.abc import Iterable

from . import system_prompts
from .image_pool import IMAGE_POOL_SIZE
from .tools.aliases import canonical_tools
from .tools.registry import TOOL_NAMES, TOOLS

_SYSTEM_HEAD = """You are an autonomous agent working inside a sealed local sandbox.

Your whole reply each turn is exactly ONE JSON object -- one message, no
prose, no commentary, nothing before or after it:
    {"tool": "<name>", "args": {...}}   to use a tool
    {"final": "<summary>"}             when the task is complete
Format discipline: never write chat-template markers -- no
"to=self", "to=commentary", "< |start|>", "< |message|>" or
"< |eom|>" -- and never emit bare JSON arguments such as
{"path": "..."} on their own. Always wrap the arguments as
{"tool": "<name>", "args": {...}}. One reply, one JSON object.
If a tool errors, read the error and adapt; do not repeat a failing call unchanged.

JSON rules that bite:
- String values must escape newlines as \\n (backslash-n). A literal line
  break inside a string value makes the JSON invalid and the reply is discarded.
- Paths are relative to /workspace: use "raytracer.py", never
  "/workspace/raytracer.py".

Tools (args are exact, and these are ALL the tools you may use):"""

_SYSTEM_TAIL = """Environment: /workspace is writable, everything else is read-only, and
you have NO internet access. Do not try to install packages or reach
the network.

Finish only with {"final": ...} once the work is verified, not merely attempted."""


def build_system_prompt(allowed_tools: Iterable[str] | None = None,
                        max_trajectory_attachments: int | None = None,
                        variant: str = "a") -> str:
    """System prompt listing only ``allowed_tools`` (all when empty/None; aliases
    resolve). Slot numbers follow ``max_trajectory_attachments`` (the pool size).
    Variant "a" is the text above; others live in ``system_prompts/``."""
    wanted = canonical_tools(allowed_tools or TOOL_NAMES)
    names = [name for name in TOOL_NAMES if name in wanted]
    if variant != "a":
        return system_prompts.render(variant, names, max_trajectory_attachments or IMAGE_POOL_SIZE)
    docs = [f"- {TOOLS[name].doc}" for name in names]
    if max_trajectory_attachments and max_trajectory_attachments != IMAGE_POOL_SIZE:
        docs = [doc.replace("10-slot", f"{max_trajectory_attachments}-slot")
                    .replace("(1-10)", f"(1-{max_trajectory_attachments})")
                    .replace("an 11th image", f"a {max_trajectory_attachments + 1}th image")
                for doc in docs]
    return _SYSTEM_HEAD + "\n" + "\n".join(docs) + "\n\n" + _SYSTEM_TAIL

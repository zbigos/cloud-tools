"""System-prompt variants kept beside the original for A/B tests.

Variant "a" lives in ``prompt_builder.py``, with its tool docs in ``tools/registry.py``. Any other variant is two files here:

- ``<variant>.md``: the prompt around the tools, with a ``{tools}`` line;
- ``<variant>_tools.md``: one ``## <tool name>`` section per tool.

``{pool}`` in either file becomes the size of the job's image pool.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

HERE = Path(__file__).parent


def tool_docs(variant: str) -> dict[str, str]:
    """Tool name -> doc text, in file order."""
    text = (HERE / f"{variant}_tools.md").read_text(encoding="utf-8")
    parts = re.split(r"^## (\w+)\n", text, flags=re.MULTILINE)
    return {name: body.strip() for name, body in zip(parts[1::2], parts[2::2])}


def render(variant: str, tools: Iterable[str], pool_size: int) -> str:
    """The system prompt documenting only ``tools`` (canonical names)."""
    docs = tool_docs(variant)
    frame = (HERE / f"{variant}.md").read_text(encoding="utf-8").strip()
    listed = "\n\n".join(f"{name}: {docs[name]}" for name in tools)
    return frame.replace("{tools}", listed).replace("{pool}", str(pool_size))

"""Short names for tools, which ``MLJobSpec.allowed_tools`` and an agent may use."""

from __future__ import annotations

from collections.abc import Iterable

TOOL_ALIASES = {"cpu_job": "spawn_cpu_job", "ml_job": "spawn_ml_job"}


def canonical_tools(tools: Iterable[str]) -> tuple[str, ...]:
    """Tool names with aliases resolved, in order, without duplicates."""
    return tuple(dict.fromkeys(TOOL_ALIASES.get(t, t) for t in tools))

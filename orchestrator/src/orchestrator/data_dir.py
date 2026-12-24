"""Where the daemon and the cookbook driver keep agent workspaces by default."""

from __future__ import annotations

import os
from pathlib import Path


def default_agents_root() -> Path:
    """``$XDG_DATA_HOME/orchestrator/agents``, or the same under ``~/.local/share``.

    Older versions ignored the variable. If their directory exists and the new
    one does not, it stays in use, so that finished jobs are still found.
    """
    old = Path.home() / ".local" / "share" / "orchestrator" / "agents"
    base = os.environ.get("XDG_DATA_HOME")
    if not base:
        return old
    new = Path(base).expanduser() / "orchestrator" / "agents"
    return old if old.is_dir() and not new.is_dir() else new

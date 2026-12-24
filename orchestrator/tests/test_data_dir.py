"""The default agents directory, shared by the daemon and the cookbook driver."""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator import JobStore
from orchestrator.agent.runtime import AgentRuntime, ScriptedBackend
from orchestrator.cookbook.config import DriverConfig
from orchestrator.data_dir import default_agents_root
from orchestrator.notifications import Router


def test_xdg_data_home_is_used_unless_only_the_old_place_exists(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old = tmp_path / "home" / ".local" / "share" / "orchestrator" / "agents"
    new = tmp_path / "xdg" / "orchestrator" / "agents"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert default_agents_root() == old
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert default_agents_root() == new

    store = JobStore(tmp_path / "jobs.db")
    runtime = AgentRuntime(store, Router(store), backend=ScriptedBackend([]))
    assert runtime.agents_root == DriverConfig(store=store).agents_root == new

    old.mkdir(parents=True)
    assert default_agents_root() == old
    new.mkdir(parents=True)
    assert default_agents_root() == new

"""The driver copies agent output to the host, so it must not follow links out."""

from pathlib import Path

import pytest

from orchestrator import JobStore
from orchestrator.cookbook.config import DriverConfig
from orchestrator.cookbook.stage_jobs import collect


def test_collect_refuses_a_link_out_of_the_workspace(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("canary")
    cfg = DriverConfig(store=JobStore(tmp_path / "jobs.db"), agents_root=tmp_path / "agents")
    out = cfg.agents_root / "job1" / "workspace" / "out"
    out.mkdir(parents=True)
    (out / "page.json").symlink_to(secret)
    dest = tmp_path / "transcripts" / "page.json"
    with pytest.raises(ValueError, match="escapes"):
        collect(cfg, "job1", "out/page.json", dest)
    assert not dest.exists()

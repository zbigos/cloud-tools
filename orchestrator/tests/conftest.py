import sys
from pathlib import Path

import pytest

# src-layout package, runnable without installing: PYTHONPATH-free test runs.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def _never_reach_a_real_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that forgets to replace podctl gets its offline provider, without keys."""
    monkeypatch.setenv("PODCTL_PROVIDER", "fake")
    monkeypatch.setenv("PODCTL_CONFIG", "/nonexistent/podctl.toml")

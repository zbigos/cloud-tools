"""Fixtures for all tests: no real provider, a web UI to talk to, a database for ``cloudctl``."""

import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

# src-layout package, runnable without installing: PYTHONPATH-free test runs.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orchestrator import JobStore
from orchestrator.server import DryRunBackend, OrchestratorApp, make_server


@pytest.fixture(autouse=True)
def _never_reach_a_real_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that forgets to replace podctl gets its offline provider, without keys."""
    monkeypatch.setenv("PODCTL_PROVIDER", "fake")
    monkeypatch.setenv("PODCTL_CONFIG", "/nonexistent/podctl.toml")


@pytest.fixture
def app(tmp_path: Path) -> OrchestratorApp:
    """An app that runs nothing by itself. Tests call ``tick()``."""
    return OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                           owner_id="user:zbign", tick_seconds=60.0)


@pytest.fixture
def client(app: OrchestratorApp) -> Iterator[tuple[OrchestratorApp, int]]:
    """The app behind a real web server, and its port. See ``web_client.req``."""
    server = make_server(app, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield app, server.server_address[1]
    server._stop.set()  # type: ignore[attr-defined]
    server.shutdown()
    server.server_close()


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
       capsys: pytest.CaptureFixture[str]) -> tuple[JobStore, pytest.CaptureFixture[str]]:
    """A database for ``cloudctl --db``, and what the command prints."""
    monkeypatch.setattr("sys.argv", ["cloudctl"])
    return JobStore(tmp_path / "jobs.db"), capsys

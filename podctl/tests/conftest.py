"""Shared fixtures: the CLI on the offline ``fake`` provider, with ssh stubbed out."""

from collections.abc import Callable
from pathlib import Path

import pytest
from fake_cloud import FakeCloud

from podctl import workload
from podctl.providers.base import Provider


@pytest.fixture
def cloud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeCloud:
    fake = FakeCloud(tmp_path)
    fake.configure()
    (tmp_path / "id.pub").write_text("ssh-ed25519 AAAA test")
    monkeypatch.setenv("PODCTL_CONFIG", str(fake.config))
    monkeypatch.setenv("FAKE_READ_KEY", "r")
    monkeypatch.setenv("FAKE_WRITE_KEY", "w")
    monkeypatch.setattr(Provider, "lookup_delay", 0.0)
    return fake


@pytest.fixture
def ssh(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Replace ssh. ``ssh(command=fn)`` sets what running the command does."""
    def install(command: Callable[[], int] = lambda: 0) -> None:
        monkeypatch.setattr(workload, "wait_for_ssh", lambda t, timeout=0: None)
        monkeypatch.setattr(workload, "download_path", lambda t, remote, local: None)
        monkeypatch.setattr(workload, "upload_dir", lambda t, local: None)
        monkeypatch.setattr(workload, "ssh_exec",
                            lambda t, cmd, cwd=None: command() if cwd else 0)
    install()
    return install

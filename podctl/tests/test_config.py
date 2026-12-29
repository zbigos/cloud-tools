"""Which config file is read, and what happens if it isn't there."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from podctl.cli import main
from podctl.config import Config, ConfigError


def test_a_config_that_was_asked_for_must_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Falling back to the defaults would silently drop max_cost_per_hr."""
    missing = tmp_path / "typo.toml"
    with pytest.raises(ConfigError, match="typo.toml"):
        Config.load(missing)
    monkeypatch.setenv("PODCTL_CONFIG", str(missing))
    with pytest.raises(ConfigError, match="typo.toml"):
        Config.load()
    result = CliRunner().invoke(main, ["--config", str(missing), "providers"])
    assert result.exit_code == 2 and "no config file at" in result.output


def test_no_file_at_the_default_place_is_fine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PODCTL_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert Config.load().default_provider == "runpod"

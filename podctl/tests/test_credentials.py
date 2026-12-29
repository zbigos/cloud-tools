"""Where keys come from, which scope may use which key, and that they never show up in output."""

from pathlib import Path

import pytest

from podctl.config import Config
from podctl.credentials import (
    CommandSource, CredentialError, CredentialResolver, CredentialSource, EnvSource, Scope, Secret,
)


def test_secret_never_prints() -> None:
    s = Secret("rpa_SUPERSECRET", "env:X")
    assert "SUPERSECRET" not in repr(s) and "SUPERSECRET" not in str(s) and "SUPERSECRET" not in f"{s}"
    assert s.reveal() == "rpa_SUPERSECRET"
    with pytest.raises(TypeError):
        import pickle
        pickle.dumps(s)


def test_env_names() -> None:
    env = {"RUNPOD_READ_KEY": "r", "RUNPOD_API_KEY": "w"}
    src = EnvSource(env)
    read, write = src.get("runpod", Scope.READ), src.get("runpod", Scope.WRITE)
    assert read and read.reveal() == "r"
    assert write and write.reveal() == "w" and write.source == "env:RUNPOD_API_KEY"


def test_write_never_falls_back_to_read() -> None:
    r = CredentialResolver([EnvSource({"RUNPOD_READ_KEY": "r"})])
    assert r.get("runpod", Scope.READ).reveal() == "r"
    with pytest.raises(CredentialError, match="no write credential"):
        r.get("runpod", Scope.WRITE)


def test_read_falls_back_to_write() -> None:
    r = CredentialResolver([EnvSource({"RUNPOD_WRITE_KEY": "w"})])
    assert r.get("runpod", Scope.READ).reveal() == "w"


def test_write_key_resolved_lazily() -> None:
    calls: list[Scope] = []

    class Spy(CredentialSource):
        name = "spy"

        def get(self, provider: str, scope: Scope) -> Secret | None:
            calls.append(scope)
            return Secret("x", "spy") if scope is Scope.READ else None

    r = CredentialResolver([Spy()])
    r.get("runpod", Scope.READ)
    r.get("runpod", Scope.READ)
    assert calls == [Scope.READ]  # cached, and write never touched


def test_command_source(tmp_path: Path) -> None:
    src = CommandSource({("runpod", Scope.WRITE): "printf 'abc\\n'"})
    secret = src.get("runpod", Scope.WRITE)
    assert secret and secret.reveal() == "abc"
    bad = CommandSource({("runpod", Scope.WRITE): "false"})
    with pytest.raises(CredentialError, match="failed"):
        bad.get("runpod", Scope.WRITE)


def test_config_rejects_inline_secret(tmp_path: Path) -> None:
    p = tmp_path / "c.toml"
    p.write_text('[providers.runpod]\napi_key = "rpa_x"\n')
    with pytest.raises(CredentialError, match="inline secret"):
        Config.load(p)


def test_config_command_wiring(tmp_path: Path) -> None:
    p = tmp_path / "c.toml"
    p.write_text('credential_sources = ["command"]\n[providers.runpod.credentials]\nread_command = "echo fromcmd"\n')
    assert Config.load(p).resolver().get("runpod", Scope.READ).reveal() == "fromcmd"

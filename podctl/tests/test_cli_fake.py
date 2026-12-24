"""The CLI's everyday commands on the offline provider: listing, creating, auto-stop, keys."""

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner, Result

from podctl.cli import main


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'default_provider = "fake"\n[providers.fake]\nstate_file = "{tmp_path}/state.json"\n'
                   f'ssh_private_key = "{tmp_path}/id"\nmax_cost_per_hr = 1.0\n'
                   f'ssh_host = "127.0.0.1"\nssh_port = 2299\n')
    (tmp_path / "id.pub").write_text("ssh-ed25519 AAAA test")
    monkeypatch.setenv("PODCTL_CONFIG", str(cfg))
    monkeypatch.setenv("FAKE_READ_KEY", "r")
    monkeypatch.delenv("FAKE_WRITE_KEY", raising=False)
    return monkeypatch


def run(*args: str) -> Result:
    return CliRunner().invoke(main, list(args), catch_exceptions=False)


def test_read_commands(env: pytest.MonkeyPatch) -> None:
    r = run("shapes")
    assert r.exit_code == 0 and "cpu-2-4" in r.output and "gpu-a100" not in r.output  # unavailable hidden
    assert "gpu-a100" in run("shapes", "--all").output
    assert run("--json", "balance").output.count('"balance"') == 1


def test_create_needs_write_key(env: pytest.MonkeyPatch) -> None:
    r = run("create", "--shape", "cpu-2-4", "--image", "x", "-y")
    assert r.exit_code == 2 and "no write credential" in r.output


def test_lifecycle(env: pytest.MonkeyPatch) -> None:
    env.setenv("FAKE_WRITE_KEY", "w")
    r = run("--json", "create", "--shape", "cpu-2-4", "--image", "debian", "-y")
    iid = json.loads(r.output[r.output.index("{"):])["id"]
    ls = json.loads(run("--json", "ls").output)
    assert ls["instances"][0]["id"] == iid and ls["total_cost_per_hr"] == 0.06
    assert run("destroy", iid, "-y").exit_code == 0
    assert json.loads(run("--json", "ls").output)["instances"] == []


def test_cost_cap(env: pytest.MonkeyPatch) -> None:
    env.setenv("FAKE_WRITE_KEY", "w")
    r = run("create", "--shape", "gpu-a100", "--image", "x", "-y")
    assert r.exit_code != 0 and "max_cost_per_hr" in r.output


def test_creds_status_never_prints_values(env: pytest.MonkeyPatch) -> None:
    env.setenv("FAKE_WRITE_KEY", "VERYSECRET")
    r = run("creds", "status")
    assert "env:FAKE_READ_KEY" in r.output and "env:FAKE_WRITE_KEY" in r.output and "VERYSECRET" not in r.output


def _create(*extra: str) -> tuple[Result, dict[str, Any]]:
    r = run("--json", "create", "--shape", "cpu-2-4", "--image", "debian", "-y", *extra)
    assert r.exit_code == 0, r.output
    return r, json.loads(r.output[r.output.index("{"):])


def test_create_says_no_autostop_by_default(env: pytest.MonkeyPatch) -> None:
    env.setenv("FAKE_WRITE_KEY", "w")
    r, inst = _create()
    assert "auto-stop: never" in r.output and inst["stop_at"] is None


def test_extend_adds_to_existing_stop_and_prices_it(env: pytest.MonkeyPatch) -> None:
    from datetime import datetime
    env.setenv("FAKE_WRITE_KEY", "w")
    r, inst = _create("--max-runtime", "1h")
    assert "auto-stop: " in r.output and "wipes everything outside your volume" in r.output
    before = datetime.fromisoformat(inst["stop_at"])
    r = run("extend", inst["id"], "2h", "-y")
    assert r.exit_code == 0, r.output
    assert "+$0.12" in r.output                        # 2h x $0.06/hr
    assert "total if it runs to auto-stop: 3.0h, $0.18" in r.output
    after = json.loads(run("show", inst["id"]).output)["stop_at"]
    assert abs((datetime.fromisoformat(after) - before).total_seconds() - 7200) < 2
    r = run("extend", inst["id"], "--never", "-y")
    assert "auto-stop removed" in r.output and json.loads(run("show", inst["id"]).output)["stop_at"] is None


def test_extend_without_stop_counts_from_now(env: pytest.MonkeyPatch) -> None:
    env.setenv("FAKE_WRITE_KEY", "w")
    _, inst = _create()
    r = run("extend", inst["id"], "30m", "-y")
    assert r.exit_code == 0 and "+$0.03" in r.output and "0.5h" in r.output


def test_default_max_runtime_from_config(env: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import os
    cfg = os.environ["PODCTL_CONFIG"]
    open(cfg, "a").write('default_max_runtime = "3h"\n')
    env.setenv("FAKE_WRITE_KEY", "w")
    r, inst = _create()
    assert inst["stop_at"] is not None and "(in 3.0h)" in r.output

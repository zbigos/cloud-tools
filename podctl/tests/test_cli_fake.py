import json

import pytest
from click.testing import CliRunner

from podctl.cli import main


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'default_provider = "fake"\n[providers.fake]\nstate_file = "{tmp_path}/state.json"\n'
                   f'ssh_private_key = "{tmp_path}/id"\nmax_cost_per_hr = 1.0\n'
                   f'ssh_host = "127.0.0.1"\nssh_port = 2299\n')
    (tmp_path / "id.pub").write_text("ssh-ed25519 AAAA test")
    monkeypatch.setenv("PODCTL_CONFIG", str(cfg))
    monkeypatch.setenv("FAKE_READ_KEY", "r")
    monkeypatch.delenv("FAKE_WRITE_KEY", raising=False)
    return monkeypatch


def run(*args):
    return CliRunner().invoke(main, list(args), catch_exceptions=False)


def test_read_commands(env):
    r = run("shapes")
    assert r.exit_code == 0 and "cpu-2-4" in r.output and "gpu-a100" not in r.output  # unavailable hidden
    assert "gpu-a100" in run("shapes", "--all").output
    assert run("--json", "balance").output.count('"balance"') == 1


def test_create_needs_write_key(env):
    r = run("create", "--shape", "cpu-2-4", "--image", "x", "-y")
    assert r.exit_code == 2 and "no write credential" in r.output


def test_lifecycle(env):
    env.setenv("FAKE_WRITE_KEY", "w")
    r = run("--json", "create", "--shape", "cpu-2-4", "--image", "debian", "-y")
    iid = json.loads(r.output[r.output.index("{"):])["id"]
    ls = json.loads(run("--json", "ls").output)
    assert ls["instances"][0]["id"] == iid and ls["total_cost_per_hr"] == 0.06
    assert run("destroy", iid, "-y").exit_code == 0
    assert json.loads(run("--json", "ls").output)["instances"] == []


def test_cost_cap(env):
    env.setenv("FAKE_WRITE_KEY", "w")
    r = run("create", "--shape", "gpu-a100", "--image", "x", "-y")
    assert r.exit_code != 0 and "max_cost_per_hr" in r.output


def test_creds_status_never_prints_values(env):
    env.setenv("FAKE_WRITE_KEY", "VERYSECRET")
    r = run("creds", "status")
    assert "env:FAKE_READ_KEY" in r.output and "env:FAKE_WRITE_KEY" in r.output and "VERYSECRET" not in r.output

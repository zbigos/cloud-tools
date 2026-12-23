"""`podctl model claude` end to end, as a real process, with a fake `ssh`, a
fake `claude` and a stub model server."""

import json
import os
import signal
import stat
import subprocess
import sys
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fake_pod import CLAUDE, SSH, Stub, alive, model_server, wait_until, write_command, write_config

KEY = "pk-SECRET"


class Pod:
    """One fake pod and the environment to run podctl against it."""

    def __init__(self, tmp: Path, stub: Stub) -> None:
        self.tmp, self.stub = tmp, stub
        self.running: subprocess.Popen[bytes] | None = None
        self.bin = tmp / "bin"
        self.bin.mkdir()
        write_command(self.bin, "ssh", SSH)
        write_command(self.bin, "claude", CLAUDE)
        self.config = write_config(tmp)
        (tmp / "tmpdir").mkdir()
        self.env = {
            "PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(tmp), "TMPDIR": str(tmp / "tmpdir"),
            "FAKE_READ_KEY": "r", "FAKE_WRITE_KEY": "w", "FAKE_LOG": str(tmp), "FAKE_POD_PORT": str(stub.port),
            "ANTHROPIC_API_KEY": "sk-ant-real", "CLAUDE_CODE_USE_BEDROCK": "1", "HTTPS_PROXY": "http://proxy:1",
        }
        created = self.run("--json", "create", "--shape", "cpu-2-4", "--image", "i", "-y")
        self.id = json.loads(created.stdout)["id"]

    def command(self, *args: str) -> list[str]:
        return [sys.executable, "-m", "podctl.cli", "--config", str(self.config), *args]

    def run(self, *args: str, stdin: str = "", **env: str) -> "subprocess.CompletedProcess[str]":
        return subprocess.run(self.command(*args), env={**self.env, **env}, input=stdin,
                              capture_output=True, text=True, timeout=60)

    def remember(self, **info: object) -> None:
        state = self.tmp / ".cache/podctl/serve.json"
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({self.id: info}))

    def seen(self) -> dict[str, Any]:
        """What the fake claude was given."""
        return json.loads((self.tmp / "claude.json").read_text())

    def ssh_pids(self) -> list[int]:
        found = subprocess.run(["pgrep", "-f", f"{self.bin}/ssh"], capture_output=True, text=True).stdout.split()
        return [int(p) for p in found if alive(int(p))]

    def assert_cleaned_up(self) -> None:
        wait_until(lambda: not self.ssh_pids())
        assert list((self.tmp / "tmpdir").iterdir()) == []


@pytest.fixture
def pod(tmp_path: Path) -> Iterator[Pod]:
    with model_server(Stub()) as stub:
        pod = Pod(tmp_path, stub)
        yield pod
        if pod.running and pod.running.poll() is None:  # the test failed halfway
            pod.running.terminate()
            pod.running.wait(timeout=20)


def test_runs_claude_with_the_pods_settings(pod: Pod) -> None:
    pod.stub.api_key = KEY
    pod.remember(served_name="glimmer", api_key=KEY, public=True, context=999999)
    r = pod.run("model", "claude", pod.id, "--", "-p", "fix the tests", stdin="piped in", FAKE_CLAUDE="exit 3")
    assert r.returncode == 3, r.stderr
    seen = pod.seen()
    env, settings = seen["env"], seen["settings"]["env"]
    assert settings.pop("ANTHROPIC_BASE_URL").startswith("http://127.0.0.1:")
    assert settings == {
        "ANTHROPIC_AUTH_TOKEN": KEY,
        "ANTHROPIC_MODEL": "glimmer", "ANTHROPIC_DEFAULT_HAIKU_MODEL": "glimmer",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "glimmer", "ANTHROPIC_DEFAULT_OPUS_MODEL": "glimmer",
        "CLAUDE_CODE_SUBAGENT_MODEL": "glimmer",
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "131072",  # the server's word, not the recorded pool size
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "16384", "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    }
    assert settings.items() <= env.items() and "ANTHROPIC_BASE_URL" in env
    assert "ANTHROPIC_API_KEY" not in env and "CLAUDE_CODE_USE_BEDROCK" not in env
    assert "127.0.0.1" in env["NO_PROXY"]
    # arguments and stdin arrive, the key only through the environment and a private file
    assert seen["argv"] == ["--settings", seen["settings_path"], "-p", "fix the tests"]
    assert seen["stdin"] == "piped in" and seen["mode"] == 0o600
    assert KEY not in (pod.tmp / "ssh.log").read_text() and KEY not in r.stdout + r.stderr
    # preflight went to the endpoint claude uses
    assert ("/v1/messages", {"model": "glimmer", "max_tokens": 1,
                             "messages": [{"role": "user", "content": "hi"}]}) in pod.stub.requests
    # afterwards: a reminder of the bill, a private request log, nothing left behind
    assert "still running at $0.060/hr" in r.stderr and f"podctl destroy {pod.id}" in r.stderr
    [log] = (pod.tmp / ".cache/podctl/logs").iterdir()
    assert str(log) in r.stderr and "-> POST /v1/messages" in log.read_text() and "-> POST" not in r.stderr
    assert stat.S_IMODE(log.stat().st_mode) == 0o600 and KEY not in log.read_text()
    pod.assert_cleaned_up()


def start_claude(pod: Pod) -> "subprocess.Popen[bytes]":
    """podctl in its own process group, like a foreground job of a shell."""
    p = subprocess.Popen(pod.command("model", "claude", pod.id), env={**pod.env, "FAKE_CLAUDE": "wait"},
                         stderr=subprocess.DEVNULL, start_new_session=True)
    pod.running = p
    wait_until((pod.tmp / "claude.json").exists)
    return p


def test_ctrl_c_belongs_to_claude(pod: Pod) -> None:
    p = start_claude(pod)
    os.killpg(p.pid, signal.SIGINT)
    wait_until((pod.tmp / "sigint").exists)
    seen = pod.seen()
    assert not seen["sigint_ignored"] and p.poll() is None and os.path.exists(seen["settings_path"])
    with urllib.request.urlopen(seen["env"]["ANTHROPIC_BASE_URL"] + "/v1/models", timeout=10) as reply:
        assert reply.status == 200  # the tunnel survived it as well
    (pod.tmp / "quit").touch()
    assert p.wait(timeout=20) == 7
    [log] = (pod.tmp / ".cache/podctl/logs").iterdir()
    assert "tunnel lost" not in log.read_text()  # not even a reconnect
    pod.assert_cleaned_up()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_killing_podctl_stops_claude_and_cleans_up(pod: Pod, sig: signal.Signals) -> None:
    p = start_claude(pod)
    p.send_signal(sig)
    assert p.wait(timeout=20) == 128 + sig
    assert not alive(pod.seen()["pid"])
    pod.assert_cleaned_up()


def test_claude_killed_by_a_signal(pod: Pod) -> None:
    assert pod.run("model", "claude", pod.id, FAKE_CLAUDE="killed").returncode == 128 + signal.SIGKILL
    pod.assert_cleaned_up()


def test_print_env_works_in_a_shell(pod: Pod) -> None:
    pod.remember(served_name="it's a model", api_key=None)
    r = pod.run("model", "claude", pod.id, "--print-env", "--context", "40000", "--max-output", "5000")
    assert r.returncode == 0 and f"podctl model tunnel {pod.id} --local-port 8000" in r.stderr
    assert pod.stub.requests == [] and not (pod.tmp / "claude.json").exists()
    shown = subprocess.run(["bash", "-c", f"{r.stdout}\nenv"], env=pod.env, capture_output=True, text=True).stdout
    assert "ANTHROPIC_MODEL=it's a model\n" in shown and "ANTHROPIC_BASE_URL=http://127.0.0.1:8000\n" in shown
    assert "ANTHROPIC_AUTH_TOKEN=dummy\n" in shown and "ANTHROPIC_API_KEY" not in shown
    assert "MAX_CONTEXT_TOKENS=40000\n" in shown and "MAX_OUTPUT_TOKENS=5000\n" in shown


def test_print_env_asks_a_pod_started_elsewhere(pod: Pod) -> None:
    pod.stub.models = {"id": "from-vllm", "max_model_len": 65536}
    r = pod.run("model", "claude", pod.id, "--print-env")
    assert "ANTHROPIC_MODEL=from-vllm\n" in r.stdout and "MAX_CONTEXT_TOKENS=65536\n" in r.stdout
    pod.assert_cleaned_up()


def test_unknown_context_falls_back_to_the_record_then_to_the_flag(pod: Pod) -> None:
    pod.stub.props = {}
    r = pod.run("model", "claude", pod.id)
    assert r.returncode == 2 and "pass --context" in r.stderr and not (pod.tmp / "claude.json").exists()
    pod.remember(served_name="m", context=50000)
    r = pod.run("model", "claude", pod.id)
    assert r.returncode == 0 and "using the configured 50000 tokens" in r.stderr
    assert pod.seen()["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "50000"


def test_errors_say_what_to_do(pod: Pod) -> None:
    r = pod.run("model", "claude", pod.id, FAKE_PHASE="loading model (llama)")
    assert r.returncode == 1 and "not ready (phase: loading model (llama))" in r.stderr
    pod.stub.messages_status = 404
    r = pod.run("model", "claude", pod.id)
    assert r.returncode == 2 and "/v1/messages" in r.stderr and f"podctl destroy {pod.id}" in r.stderr
    pod.stub.api_key = KEY
    r = pod.run("model", "claude", pod.id)
    assert r.returncode == 2 and "wants an API key and none is saved here" in r.stderr
    (pod.bin / "claude").unlink()
    r = pod.run("model", "claude", pod.id)
    assert r.returncode == 1 and "https://code.claude.com/docs" in r.stderr
    pod.assert_cleaned_up()


def test_local_port_in_use(pod: Pod) -> None:
    r = pod.run("model", "claude", pod.id, "--local-port", str(pod.stub.port))
    assert r.returncode == 2 and "already in use; pick another with --local-port" in r.stderr

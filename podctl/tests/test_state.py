"""serve.json holds the only copy of a public pod's API key, so nothing may lose it."""

import json
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from click.testing import CliRunner
from fake_pod import write_config

from podctl import state
from podctl.cli import main
from podctl.providers.fake import SHAPES
from podctl.serving import sizing
from podctl.serving.presets import preset_for


@pytest.fixture(autouse=True)
def file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "cache" / "serve.json"
    monkeypatch.setattr(state, "STATE_FILE", path)
    return path


def test_concurrent_writers_keep_every_entry(file: Path) -> None:
    start = threading.Barrier(20)

    def write(number: int) -> None:
        start.wait()
        state.remember(f"pod{number}", api_key=f"key{number}")

    with ThreadPoolExecutor(20) as pool:  # flock is per open file, so threads exclude each other like processes do
        list(pool.map(write, range(20)))
    assert {n: state.recall(f"pod{n}").get("api_key") for n in range(20)} == {n: f"key{n}" for n in range(20)}
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    assert sorted(p.name for p in file.parent.iterdir()) == ["serve.json", "serve.json.lock"]


@pytest.mark.parametrize("damaged", ['{"old": {"api_key": "pk-old', "[]"])
def test_damaged_file_is_set_aside(file: Path, damaged: str, caplog: pytest.LogCaptureFixture) -> None:
    file.parent.mkdir()
    file.write_text(damaged)
    file.chmod(0o644)
    assert state.recall("old") == {}
    state.forget("old")
    assert file.read_text() == damaged  # reading or forgetting never replaces it
    state.remember("new", api_key="pk-new")
    [backup] = file.parent.glob("serve.json.bad-*")
    assert backup.read_text() == damaged and stat.S_IMODE(backup.stat().st_mode) == 0o600
    assert state.recall("new") == {"api_key": "pk-new"}
    assert str(backup) in caplog.text and "pk-" not in caplog.text


def test_failed_write_keeps_the_old_file(file: Path) -> None:
    state.remember("a", api_key="pk-a")
    with pytest.raises(TypeError):
        state.remember("b", api_key=object())
    assert state.recall("a") == {"api_key": "pk-a"} and len(list(file.parent.iterdir())) == 2


@pytest.fixture
def podctl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CliRunner:
    monkeypatch.setenv("PODCTL_CONFIG", str(write_config(tmp_path)))
    monkeypatch.setenv("FAKE_READ_KEY", "r")
    monkeypatch.setenv("FAKE_WRITE_KEY", "w")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return CliRunner()


def test_model_up_records_sizing_and_destroy_forgets(file: Path, podctl: CliRunner) -> None:
    up = podctl.invoke(main, ["model", "up", "glimmer-1.5", "--shape", SHAPES[0].id, "--no-follow", "-y"],
                       catch_exceptions=False)
    assert up.exit_code == 0, up.output
    [(pod, info)] = json.loads(file.read_text()).items()
    assert (info["engine"], info["context"], info["parallel"]) == ("llama", 131072, 2)
    state.remember("other", api_key="pk-other")
    assert podctl.invoke(main, ["destroy", "missing", "-y"]).exit_code != 0
    assert podctl.invoke(main, ["destroy", pod, "-y"]).exit_code == 0
    assert list(json.loads(file.read_text())) == ["other"]


def test_sizing_reads_the_flags_that_win() -> None:
    preset = preset_for("glimmer-1.5", extra_args=["-c", "32768", "--parallel=1"])
    assert sizing.configured("llama", preset.args) == {"engine": "llama", "context": 32768, "parallel": 1}
    assert sizing.configured("vllm", ["--max-model-len=65536"]) == {
        "engine": "vllm", "context": 65536, "parallel": None}
    assert sizing.configured("vllm", ["--max-model-len", "32k"])["context"] is None  # let the server tell
    assert sizing.configured("llama", ["-c", "0"])["context"] is None                # 0 = the model's own

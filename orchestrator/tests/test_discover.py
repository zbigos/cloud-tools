"""Reading ``podctl ls``: what is listed, and that a failure is never an empty list."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from orchestrator.cpu_jobs.discover import DiscoveryError, discover_pods, parse_ls

PAYLOAD = {"instances": [
    {"id": "abc123", "name": "podctl-glimmer-1.5", "status": "running",
     "shape": "gpu:NVIDIA A40", "cost_per_hr": 0.59, "provider": "runpod",
     "created_at": "2026-12-20T10:00:08+00:00", "stop_at": "2026-12-20T12:00:04+00:00"},
    {"id": "dead", "name": "old", "status": "terminated", "shape": "cpu3m-8",
     "cost_per_hr": 0.44, "provider": "runpod"},
    {"id": "cpu1", "name": "podctl-cpu", "status": "running", "shape": "cpu3m-8",
     "cost_per_hr": 0.44, "provider": "runpod"},
]}
STATE = {"abc123": {"model": "glimmer-1.5"}}


def test_parse_ls_maps_serve_state_and_skips_terminated() -> None:
    pods = parse_ls(PAYLOAD, STATE)
    assert [p.instance_id for p in pods] == ["abc123", "cpu1"]
    assert pods[0].model == "glimmer-1.5" and pods[0].cost_per_hr == 0.59
    assert pods[0].created_at is not None and pods[1].model is None


def test_discover_pods_uses_runner(tmp_path: Path) -> None:
    state_file = tmp_path / "serve.json"
    state_file.write_text(json.dumps(STATE))

    def fake_runner(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert args[0] == ["podctl", "--json", "ls"]
        return subprocess.CompletedProcess(args[0], 0, stdout=json.dumps(PAYLOAD), stderr="")

    pods = discover_pods(serve_state_path=state_file, runner=fake_runner)
    assert len(pods) == 2 and pods[0].model == "glimmer-1.5"


@pytest.mark.parametrize("answer", [subprocess.CompletedProcess([], 2, "", "403 forbidden"),
                                    subprocess.CompletedProcess([], 0, "not json", ""),
                                    FileNotFoundError("no podctl"), subprocess.TimeoutExpired("podctl", 60)])
def test_a_failed_ls_is_an_error_not_an_empty_list(
        answer: subprocess.CompletedProcess[str] | Exception) -> None:
    def runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        if isinstance(answer, Exception):
            raise answer
        return answer

    with pytest.raises(DiscoveryError):
        discover_pods(runner=runner)

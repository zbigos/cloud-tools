import json
import subprocess

from orchestrator.discover import discover_pods, parse_ls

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


def test_parse_ls_maps_serve_state_and_skips_terminated():
    pods = parse_ls(PAYLOAD, STATE)
    assert [p.instance_id for p in pods] == ["abc123", "cpu1"]
    assert pods[0].model == "glimmer-1.5" and pods[0].cost_per_hr == 0.59
    assert pods[0].created_at is not None and pods[1].model is None


def test_discover_pods_uses_runner(tmp_path):
    state_file = tmp_path / "serve.json"
    state_file.write_text(json.dumps(STATE))

    def fake_runner(*args, **kwargs):
        assert args[0] == ["podctl", "--json", "ls"]
        return subprocess.CompletedProcess(args[0], 0, stdout=json.dumps(PAYLOAD), stderr="")

    pods = discover_pods(serve_state_path=state_file, runner=fake_runner)
    assert len(pods) == 2 and pods[0].model == "glimmer-1.5"


def test_discover_pods_swallows_failures():
    def boom(*args, **kwargs):
        raise FileNotFoundError("no podctl")

    assert discover_pods(runner=boom) == []

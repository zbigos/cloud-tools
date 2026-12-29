"""Whatever goes wrong around a create call, no pod is left behind unnoticed."""

import json
import os
import signal
from collections.abc import Callable
from datetime import datetime, timezone
from decimal import Decimal

import pytest
import requests
import responses
from fake_cloud import FakeCloud

from podctl.credentials import CredentialResolver, EnvSource
from podctl.models import Instance, InstanceSpec, Kind, Shape
from podctl.providers.base import OutcomeUnknown, Provider, ProviderError
from podctl.providers.fake import FakeProvider
from podctl.providers.runpod import API_BASE, RunPodProvider

real_create = FakeProvider.create_instance


def _run(cloud: FakeCloud, *extra: str) -> tuple[int, str]:
    result = cloud.cli("run", "--shape", "cpu-2-4", "--image", "x", "-y",
                       "--events", str(cloud.events_path), *extra, "--", "true")
    return result.exit_code, result.output


@pytest.mark.parametrize("error", [KeyboardInterrupt(), OutcomeUnknown("read timed out"),
                                   ProviderError("bad gateway", status=502), RuntimeError("bug")])
def test_a_pod_whose_create_call_failed_is_destroyed(cloud: FakeCloud, ssh: Callable[..., None], error: BaseException,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    def create_then_fail(self: FakeProvider, spec: InstanceSpec) -> Instance:
        real_create(self, spec)
        raise error

    monkeypatch.setattr(FakeProvider, "create_instance", create_then_fail)
    _run(cloud)
    assert cloud.pods() == []
    names = [e["event"] for e in cloud.events()]
    assert "created" not in names and "destroyed" in names and names[-1] == "finished"


def test_the_pod_is_found_even_if_it_shows_up_late(cloud: FakeCloud, ssh: Callable[..., None],
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    lookups: list[str] = []
    real_find = Provider.find_by_name

    def create_then_fail(self: FakeProvider, spec: InstanceSpec) -> Instance:
        real_create(self, spec)
        raise OutcomeUnknown("read timed out")

    def late(self: Provider, name: str) -> list[Instance]:
        lookups.append(name)
        if len(lookups) == 1:
            raise ProviderError("still down")
        return real_find(self, name) if len(lookups) > 2 else []

    monkeypatch.setattr(FakeProvider, "create_instance", create_then_fail)
    monkeypatch.setattr(FakeProvider, "find_by_name", late)
    _run(cloud)
    assert len(lookups) == 3 and lookups[0].startswith("podctl-") and cloud.pods() == []


def test_says_so_when_it_cannot_tell(cloud: FakeCloud, ssh: Callable[..., None],
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: FakeProvider, *args: object) -> list[Instance]:
        raise OutcomeUnknown("network is down")

    monkeypatch.setattr(FakeProvider, "create_instance", fail)
    monkeypatch.setattr(FakeProvider, "find_by_name", fail)
    code, output = _run(cloud)
    assert code == 2 and "may exist and be billing" in output
    failed = [e for e in cloud.events() if e["event"] == "destroy_failed"]
    assert failed and failed[0]["id"] is None


def test_signals_during_cleanup_do_not_abort_the_destroy(cloud: FakeCloud, ssh: Callable[..., None],
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    real_destroy = FakeProvider.destroy_instance

    def interrupted_command() -> int:
        os.kill(os.getpid(), signal.SIGTERM)
        return 0

    def destroy(self: FakeProvider, instance_id: str) -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGINT)
        real_destroy(self, instance_id)

    monkeypatch.setattr(FakeProvider, "destroy_instance", destroy)
    ssh(command=interrupted_command)
    before = signal.getsignal(signal.SIGTERM)
    code, _ = _run(cloud)
    assert code == 1 and cloud.pods() == []
    assert signal.getsignal(signal.SIGTERM) is before  # and the handlers are put back


def test_a_taken_name_is_refused(cloud: FakeCloud, ssh: Callable[..., None]) -> None:
    cloud.cli("create", "--shape", "cpu-2-4", "--image", "x", "-y", "--no-wait", "--name", "mine")
    code, output = _run(cloud, "--name", "mine")
    assert code == 2 and "already exists" in output
    assert [p["name"] for p in cloud.pods()] == ["mine"]  # and the other pod is left alone


def test_model_up_failure_ends_with_the_destroy_command(cloud: FakeCloud, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = Shape("fake", "cpu-2-4", Kind.GPU, "n", gpu_memory_gb=80, price_per_hr=Decimal("0.06"), available=True)
    monkeypatch.setattr(FakeProvider, "list_shapes", lambda self, kind=None: [gpu])

    def never_ready(self: FakeProvider, *args: object, **kwargs: object) -> Instance:
        raise TimeoutError("not ready after 1800s")

    monkeypatch.setattr(FakeProvider, "wait_until_usable", never_ready)
    monkeypatch.setattr("podctl.state.STATE_FILE", cloud.dir / "serve.json")
    for args in (["model", "up", "glimmer", "-y"], ["create", "--shape", "cpu-2-4", "--image", "x", "-y"]):
        result = cloud.cli(*args)
        pod = cloud.pods()[-1]["id"]
        assert result.exit_code == 1 and "still running and billing" in result.output
        assert result.output.rstrip().endswith(f"podctl destroy {pod}")
    assert "glimmer" in (cloud.dir / "serve.json").read_text()  # and not in the real one in ~/.cache


def _runpod() -> RunPodProvider:
    return RunPodProvider(CredentialResolver([EnvSource({"RUNPOD_WRITE_KEY": "w", "RUNPOD_READ_KEY": "r"})]))


@pytest.mark.parametrize(("matching", "recovered"), [(1, True), (0, False), (2, False)])
@responses.activate
def test_runpod_recovers_a_create_whose_answer_was_lost(matching: int, recovered: bool,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RunPodProvider, "lookup_delay", 0.0)
    responses.get(f"{API_BASE}/catalog/cpus", json={"cpus": []})
    responses.get(f"{API_BASE}/catalog/gpus", json={"gpus": []})
    responses.post(f"{API_BASE}/pods", body=requests.ReadTimeout("t"))

    def listing(request: requests.PreparedRequest) -> tuple[int, dict[str, str], str]:
        name = json.loads(responses.calls[2].request.body or "")["name"]
        now = datetime.now(timezone.utc).isoformat()
        pods = [{"id": f"p{n}", "name": name, "status": "RUNNING", "createdAt": now} for n in range(matching)]
        old = {"id": "old", "name": name, "status": "RUNNING", "createdAt": "2026-01-01T00:00:00Z"}
        return 200, {}, json.dumps({"pods": [*pods, old]})

    responses.add_callback(responses.GET, f"{API_BASE}/pods", callback=listing)
    if recovered:
        assert _runpod().create_instance(InstanceSpec(shape="cpu3c-2", image="i")).id == "p0"
    else:
        with pytest.raises(OutcomeUnknown):
            _runpod().create_instance(InstanceSpec(shape="cpu3c-2", image="i"))
    assert sum(c.request.method == "POST" for c in responses.calls) == 1  # never tried twice

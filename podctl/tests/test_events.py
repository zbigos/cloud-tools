"""``podctl run --events``: the record other programs rely on."""

import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from fake_cloud import FakeCloud

from podctl import workload
from podctl.events import EventLog, error_kind
from podctl.providers.base import OutcomeUnknown, ProviderError
from podctl.providers.fake import FakeProvider


def _run(cloud: FakeCloud, *extra: str) -> int:
    return cloud.cli("run", "--shape", "cpu-2-4", "--image", "x", "-y", "--name", "job-1",
                     "--events", str(cloud.events_path), *extra, "--", "true").exit_code


def _names(cloud: FakeCloud) -> list[str]:
    return [e["event"] for e in cloud.events()]


def test_a_full_run_is_recorded_in_order(cloud: FakeCloud, ssh: Callable[..., None], tmp_path: Path) -> None:
    assert _run(cloud, "--max-runtime", "10m", "--upload", str(tmp_path),
                "--download", "a", str(tmp_path / "A"), "--download", "b", str(tmp_path / "B")) == 0
    assert _names(cloud) == ["started", "creating", "created", "uploading", "running", "exit",
                             "downloading", "destroying", "destroyed", "finished"]
    events = {e["event"]: e for e in cloud.events()}
    assert events["creating"]["name"] == events["created"]["name"] == "job-1"
    assert events["created"]["cost_per_hr"] == 0.06 and events["created"]["shape"] == "cpu-2-4"
    assert events["created"]["stop_at"] and events["created"]["id"] == events["destroyed"]["id"]
    assert events["exit"]["rc"] == events["finished"]["rc"] == 0
    assert all(e["ts"].endswith("+00:00") for e in cloud.events())


def test_every_download_is_fetched(cloud: FakeCloud, ssh: Callable[..., None], tmp_path: Path,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[str] = []

    def download(target: object, remote: str, local: Path) -> None:
        fetched.append(remote.rsplit("/", 1)[-1])
        if remote.endswith("a"):
            raise ProviderError("no such file")

    monkeypatch.setattr(workload, "download_path", download)
    assert _run(cloud, "--download", "a", str(tmp_path), "--download", "b", str(tmp_path)) == 2
    assert fetched == ["a", "b"]  # the missing one doesn't cost us the other
    assert _names(cloud)[-4:] == ["destroying", "destroyed", "error", "finished"]


def test_command_output_never_reaches_the_event_file(cloud: FakeCloud, ssh: Callable[..., None]) -> None:
    # A child process that writes to every descriptor it was given.
    forge = 'for fd in /proc/self/fd/*; do echo \'{"event": "destroyed"}\' > "$fd"; done 2>/dev/null; exit 3'
    ssh(command=lambda: subprocess.run(["bash", "-c", forge], stdout=subprocess.DEVNULL).returncode)
    assert _run(cloud) == 3
    assert _names(cloud).count("destroyed") == 1
    assert cloud.events()[-1] == {**cloud.events()[-1], "event": "finished", "rc": 3}


def test_capacity_rejection_is_marked_retryable(cloud: FakeCloud, ssh: Callable[..., None],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    def full(self: FakeProvider, spec: object) -> None:
        raise ProviderError("POST /pods: 400: There are no longer any instances available", status=400)

    monkeypatch.setattr(FakeProvider, "create_instance", full)
    assert _run(cloud) == 2
    assert _names(cloud) == ["started", "creating", "error", "finished"]
    assert cloud.events()[2]["kind"] == "capacity"


@pytest.mark.parametrize(("error", "kind"), [
    (ProviderError("busy", status=429), "provider"),
    (ProviderError("oops", status=503), "provider"),
    (OutcomeUnknown("timed out"), "provider"),
    (ProviderError("500: no longer any instances available", status=500), "capacity"),
    (ProviderError('409: {"code": "CPU_CONCURRENCY_EXCEEDED"}', status=409), "limit"),
    (ProviderError("409: name taken", status=409), "other"),
    (ProviderError("bad shape", status=400), "other"),
    (KeyboardInterrupt(), "other"),
])
def test_error_kinds(error: BaseException, kind: str) -> None:
    assert error_kind(error) == kind


def test_failure_before_anything_was_created_is_recorded(cloud: FakeCloud) -> None:
    cloud.configure(max_cost_per_hr=0.01)
    assert _run(cloud) == 1
    assert _names(cloud) == ["started", "error", "finished"]
    assert "max_cost_per_hr" in cloud.events()[1]["message"] and cloud.events()[1]["kind"] == "other"


def test_unwritable_event_file_stops_the_run_before_it_costs_anything(cloud: FakeCloud) -> None:
    result = cloud.cli("run", "--shape", "cpu-2-4", "--image", "x", "-y", "--events", "/dev/full", "--", "true")
    assert result.exit_code != 0 and cloud.pods() == []


def test_no_path_means_no_file() -> None:
    EventLog().emit("creating", name="x", must=True)

"""Files of agent-spawned CPU jobs: staged outside the workspace, copied back."""

import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from agent_helpers import Agent, call
from fake_podctl import FakePodctl

from orchestrator import CPUJobSpec, Job, JobStatus
from orchestrator.cpu_jobs.executor import PodctlExecutor
from orchestrator.server import OrchestratorApp

CPU = {"shape": "cpu3c-2", "image": "i", "command": "c"}

Work = Callable[[CPUJobSpec], None]


@pytest.fixture
def agent(tmp_path: Path) -> Agent:
    return Agent(tmp_path)


def _spawn(agent: Agent, prepare: str = "true", **spec: Any) -> tuple[Job, dict[str, Any], list[Job]]:
    job = agent.job()
    results, _ = agent.run(job, call("exec", command=prepare),
                           call("spawn_cpu_job", spec={**CPU, **spec}))
    return job, results[1], agent.store.children(job.id)


def _run(agent: Agent, child: Job, work: Work, exit_code: int = 0) -> Job:
    """Run the job to its end. ``work(spec)`` happens where the pod's command would run."""
    podctl = FakePodctl(agent.root.parent / "cloud", rc=exit_code)
    podctl.hold("running")
    app = OrchestratorApp(agent.store, cpu_executor=PodctlExecutor(podctl_bin=podctl.bin), discover=lambda: [])
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    app.tick()
    work(child.spec)  # type: ignore[arg-type]
    podctl.release("running")
    deadline = time.monotonic() + 10
    while app.ledger.open_runs():
        assert time.monotonic() < deadline
        app.tick()
        time.sleep(0.01)
    return agent.store.get_job(child.id)


def _staged(agent: Agent, job: Job) -> list[Path]:
    """Job directories left in outgoing/ and incoming/."""
    return [p for kind in ("outgoing", "incoming") for p in (agent.root / job.id / kind).glob("*")]


def _write(text: str) -> Work:
    def work(spec: CPUJobSpec) -> None:
        for d in spec.downloads:
            Path(d.local).parent.mkdir(parents=True, exist_ok=True)
            Path(d.local).write_text(text)
    return work


def _nothing(spec: CPUJobSpec) -> None:
    pass


@pytest.mark.parametrize("spec", [
    {"upload": "/etc"}, {"upload": ".."}, {"upload": "a/.."}, {"upload": "link"},
    {"downloads": [{"remote": "x", "local": "/tmp/x"}]},
    {"downloads": [{"remote": "x", "local": "../../x"}]},
    {"upload": ".", "downloads": [{"remote": "x", "local": "link/x"}]}])
def test_paths_outside_the_workspace_are_refused(agent: Agent, tmp_path: Path,
                                                 spec: dict[str, Any]) -> None:
    job, result, children = _spawn(agent, f"mkdir a; ln -s {tmp_path} link", **spec)
    assert children == [] and _staged(agent, job) == []
    assert "relative to your workspace" in result["error"]


def test_upload_is_a_snapshot_without_symlinks(agent: Agent, tmp_path: Path) -> None:
    (tmp_path / "secret").write_text("SECRET")
    job, result, [child] = _spawn(
        agent, f"mkdir src; echo v1 > src/a; ln -s {tmp_path}/secret src/leak", upload="src")
    # The agent goes on and swaps the directory before the job starts.
    workspace = agent.workspace(job)
    (workspace / "src").rename(workspace / "old")
    (workspace / "src").symlink_to(tmp_path)
    seen: dict[str, str] = {}

    def read_upload(spec: CPUJobSpec) -> None:
        assert spec.upload
        seen.update({p.name: p.read_text() for p in Path(spec.upload).iterdir() if p.is_file()})

    _run(agent, child, read_upload)
    assert seen == {"a": "v1\n"}
    assert result["not_uploaded"] == ["leak"]


def test_results_reach_the_workspace_before_the_job_is_done(agent: Agent,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    job, _, [child] = _spawn(agent, "mkdir results; echo old > out.ppm", upload=".", downloads=[
        {"remote": "out.ppm", "local": "out.ppm"}, {"remote": "b", "local": "results/new/b"}])
    out = agent.workspace(job) / "out.ppm"
    seen: list[str] = []
    real = agent.store.update_status

    def update_status(job_id: str, status: JobStatus, **kw: Any) -> Job:
        if status is JobStatus.SUCCEEDED:
            seen.append(out.read_text())
        return real(job_id, status, **kw)

    monkeypatch.setattr(agent.store, "update_status", update_status)
    assert _run(agent, child, _write("pixels")).status is JobStatus.SUCCEEDED
    assert seen == ["pixels"]
    assert (agent.workspace(job) / "results/new/b").read_text() == "pixels"
    assert _staged(agent, job) == []


def test_downloaded_directories_lose_their_symlinks(agent: Agent, tmp_path: Path) -> None:
    (tmp_path / "secret").write_text("SECRET")
    job, _, [child] = _spawn(agent, downloads=[{"remote": "d", "local": "."}])

    def work(spec: CPUJobSpec) -> None:
        folder = Path(spec.downloads[0].local) / "d"
        folder.mkdir(parents=True)
        (folder / "f").write_text("ok")
        (folder / "leak").symlink_to(tmp_path / "secret")

    assert _run(agent, child, work).status is JobStatus.SUCCEEDED
    assert [p.name for p in (agent.workspace(job) / "d").iterdir()] == ["f"]


def test_destination_swapped_for_a_symlink_fails_the_job(agent: Agent, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    job, _, [child] = _spawn(agent, "mkdir out", downloads=[{"remote": "x", "local": "out/x"}])
    (agent.workspace(job) / "out").rmdir()
    (agent.workspace(job) / "out").symlink_to(outside)
    done = _run(agent, child, _write("planted"))
    assert list(outside.iterdir()) == []
    assert done.status is JobStatus.FAILED
    assert done.error and "could not be copied to 'out/x'" in done.error
    assert _staged(agent, job) == []


def test_missing_result_fails_a_job_that_claims_success(agent: Agent) -> None:
    _, _, [child] = _spawn(agent, downloads=[{"remote": "x.bin", "local": "x.bin"}])
    done = _run(agent, child, _nothing)
    assert done.status is JobStatus.FAILED
    assert done.error and "'x.bin' was not downloaded" in done.error


def test_failed_command_keeps_its_own_error(agent: Agent) -> None:
    job, _, [child] = _spawn(agent, downloads=[{"remote": "x", "local": "x"}])
    done = _run(agent, child, _nothing, exit_code=7)
    assert (done.status, done.exit_code, done.error) == (JobStatus.FAILED, 7, "podctl run exited 7")
    assert _staged(agent, job) == []


def test_cancelling_a_queued_job_discards_its_files(agent: Agent) -> None:
    job, _, [child] = _spawn(agent, upload=".", downloads=[{"remote": "x", "local": "x"}])
    assert len(_staged(agent, job)) == 2
    OrchestratorApp(agent.store, discover=lambda: []).cancel_job(child.id)
    assert _staged(agent, job) == []


def test_a_retry_after_no_capacity_still_has_its_upload(agent: Agent) -> None:
    job, _, [child] = _spawn(agent, "echo v1 > a", upload=".")
    podctl = FakePodctl(agent.root.parent / "cloud", no_capacity=1)
    now = datetime.now(timezone.utc)
    app = OrchestratorApp(agent.store, cpu_executor=PodctlExecutor(podctl_bin=podctl.bin), clock=lambda: now)
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    deadline = time.monotonic() + 10
    while not agent.store.get_job(child.id).is_terminal or app.ledger.open_runs():
        assert time.monotonic() < deadline
        run = app.ledger.get(child.id)
        if run and run.not_before:
            assert len(_staged(agent, job)) == 1
            now = run.not_before
        app.tick()
        time.sleep(0.01)
    assert len(podctl.calls("run")) == 2
    assert agent.store.get_job(child.id).status is JobStatus.SUCCEEDED and _staged(agent, job) == []


def test_an_agents_cpu_job_cannot_be_queued_again(agent: Agent) -> None:
    _, _, [child] = _spawn(agent, upload=".")
    _run(agent, child, _nothing, exit_code=1)
    with pytest.raises(ValueError, match="uploaded files are gone"):
        agent.store.requeue(child.id)

import time
from pathlib import Path

from orchestrator.cpu import CPUJobSpec, DownloadSpec
from orchestrator.executor import PodctlExecutor, build_run_argv
from orchestrator.schema import JobStatus, LifetimeMode


def _spec(**kw):
    return CPUJobSpec(shape="cpu3c-2", image="python:3.12-slim", command="python3 job.py", **kw)


def test_build_run_argv_basic():
    argv = build_run_argv(_spec(upload=".", downloads=(DownloadSpec("out.ppm", "out.ppm"),)),
                          base_dir=Path("/work"))
    assert argv[:3] == ["podctl", "run", "--shape"]
    assert "--upload" in argv and "/work" in argv
    assert "--download" in argv and "/work/out.ppm" in argv
    assert "--max-runtime" in argv and argv[argv.index("--max-runtime") + 1] == "30m"
    assert argv[-2:] == ["--", "python3 job.py"]


def test_build_run_argv_setup_commands_and_time_bound():
    argv = build_run_argv(_spec(setup_commands=("pip install -e .",),
                                lifetime=LifetimeMode.TERMINATE_TIME_BOUND,
                                lifetime_bound_s=600))
    assert argv[-1] == "pip install -e . && python3 job.py"
    assert argv[argv.index("--max-runtime") + 1] == "10m"


class FakeExecutor:
    """Records calls, reports phases, returns a scripted exit code."""

    def __init__(self, rc=0):
        self.rc = rc
        self.calls = []

    def execute(self, spec, *, on_phase, on_instance=None):
        self.calls.append(spec.command)
        for phase in ("provisioning", "running", "collecting", "destroying"):
            on_phase(phase)
        return self.rc


def test_scheduler_runs_cpu_jobs_via_executor(tmp_path):
    from orchestrator import JobStore
    from orchestrator.server import OrchestratorApp

    fake = FakeExecutor()
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), cpu_executor=fake)
    app.set_scheduler_running(True)
    app.create_cpu_job(shape="cpu3c-2", image="python:3.12-slim", command="python3 job.py")
    deadline = time.time() + 5
    while time.time() < deadline:
        app.tick()
        jobs = app.store.list_jobs()
        if jobs[0].status is JobStatus.SUCCEEDED:
            break
        time.sleep(0.05)
    assert jobs[0].status is JobStatus.SUCCEEDED
    assert fake.calls == ["python3 job.py"]
    events = [n.event.value for n in app.store.list_notifications()]
    assert "job_queued" in events and "job_status" in events


def test_capacity_rejection_retried(monkeypatch):
    import subprocess as _sp
    from orchestrator import executor as ex

    calls = {"n": 0}

    def fake_run(argv, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return _sp.CompletedProcess(argv, 2, stdout="",
                                        stderr="error: 400: no longer any instances available")
        return _sp.CompletedProcess(argv, 0, stdout="", stderr="created abc123\n")

    monkeypatch.setattr(ex.subprocess, "run", fake_run)
    monkeypatch.setattr(ex.time, "sleep", lambda *_: None)
    phases, instances = [], []
    rc = PodctlExecutor().execute(_spec(), on_phase=phases.append, on_instance=instances.append)
    assert rc == 0 and calls["n"] == 2
    assert instances == ["abc123"]
    assert phases == ["provisioning", "provisioning", "running", "collecting", "destroying"]


def test_failed_executor_marks_job_failed(tmp_path):
    from orchestrator import JobStore
    from orchestrator.server import OrchestratorApp

    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), cpu_executor=FakeExecutor(rc=1))
    app.set_scheduler_running(True)
    app.create_cpu_job(shape="cpu3c-2", image="python:3.12-slim", command="boom")
    deadline = time.time() + 5
    while time.time() < deadline:
        app.tick()
        job = app.store.list_jobs()[0]
        if job.is_terminal:
            break
        time.sleep(0.05)
    assert job.status is JobStatus.FAILED and job.exit_code == 1

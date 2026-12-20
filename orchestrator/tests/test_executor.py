import threading
import time
from pathlib import Path

from orchestrator.cpu import CPUJobSpec, DownloadSpec
from orchestrator.executor import PodctlExecutor, RunHandle, build_run_argv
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

    def execute(self, spec, *, on_phase, on_instance=None, on_progress=None, on_started=None):
        self.calls.append(spec.command)
        for phase in ("allocating", "provisioning", "running", "collecting", "destroying"):
            on_phase(phase)
        return self.rc


def test_phases_skipping_running_still_fail_cleanly(tmp_path):
    # podctl run failing after instance creation but before exec yields
    # provisioning -> destroying with no running in between; the job must
    # end FAILED with the real exit code, not a transition error.
    from orchestrator import JobStore
    from orchestrator.server import OrchestratorApp

    class SkippingExecutor:
        def execute(self, spec, *, on_phase, on_instance=None, on_progress=None,
                    on_started=None):
            on_phase("allocating")
            on_phase("provisioning")
            on_phase("destroying")
            return 2

    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), cpu_executor=SkippingExecutor())
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    app.create_cpu_job(shape="cpu3c-2", image="python:3.12-slim", command="python3 job.py")
    deadline = time.time() + 5
    while time.time() < deadline:
        app.tick()
        jobs = app.store.list_jobs()
        if jobs[0].status is JobStatus.FAILED:
            break
        time.sleep(0.05)
    assert jobs[0].status is JobStatus.FAILED
    assert jobs[0].error == "podctl run exited 2"


def test_scheduler_runs_cpu_jobs_via_executor(tmp_path):
    from orchestrator import JobStore
    from orchestrator.server import OrchestratorApp

    fake = FakeExecutor()
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), cpu_executor=fake)
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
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


class FakePopen:
    """A Popen stand-in: streams canned lines from stdout, returns a canned rc."""

    def __init__(self, argv, lines, rc, **kw):
        self.stdout = iter(lines)
        self._rc = rc
        self.args = argv

    def wait(self, *args, **kw):
        return self._rc


def _patch_popen(monkeypatch, attempts):
    """attempts: list of (lines, rc) served in order, one per Popen call."""
    calls = {"n": 0}

    def fake_popen(argv, **kw):
        lines, rc = attempts[calls["n"]]
        calls["n"] += 1
        return FakePopen(argv, lines, rc)

    monkeypatch.setattr("orchestrator.executor.subprocess.Popen", fake_popen)
    monkeypatch.setattr("orchestrator.executor.time.sleep", lambda *_: None)
    return calls


def test_capacity_rejection_retried(monkeypatch):
    calls = _patch_popen(monkeypatch, [
        (["error: 400: no longer any instances available\n"], 2),
        (["created abc123\n"], 0),
    ])
    phases, instances = [], []
    rc = PodctlExecutor().execute(_spec(), on_phase=phases.append, on_instance=instances.append)
    assert rc == 0 and calls["n"] == 2
    assert instances == ["abc123"]
    # One allocating across both attempts (no instance yet), then the
    # full sequence once the second attempt creates one.
    assert phases == ["allocating", "provisioning", "running", "collecting", "destroying"]


def test_streaming_reports_instance_phases_and_progress_as_they_happen(monkeypatch):
    # The old blocking capture only learned about the instance after the
    # whole run finished; streaming must fire running/progress mid-flight.
    _patch_popen(monkeypatch, [([
        "created xyz789 (cpu3c-2, $0.06/hr)\n",
        "  $ python3 job.py\n",
        "PROGRESS 10\n",
        "PROGRESS 50\n",
        "  downloading out.ppm -> /work/out.ppm\n",
        "destroyed xyz789\n",
    ], 0)])
    phases, instances, progress = [], [], []
    rc = PodctlExecutor().execute(_spec(), on_phase=phases.append,
                                  on_instance=instances.append, on_progress=progress.append)
    assert rc == 0
    assert instances == ["xyz789"]
    assert phases == ["allocating", "provisioning", "running", "collecting", "destroying"]
    assert progress == [10, 50]


def test_cpu_jobs_wait_for_auto_pod_creation(tmp_path):
    from orchestrator import JobStore
    from orchestrator.server import OrchestratorApp

    fake = FakeExecutor()
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), cpu_executor=fake)
    app.set_scheduler_running(True)  # scheduler on, auto-creation still off
    app.create_cpu_job(shape="cpu3c-2", image="python:3.12-slim", command="python3 job.py")
    for _ in range(5):
        app.tick()
    assert app.store.list_jobs()[0].status is JobStatus.QUEUED
    assert fake.calls == []
    app.set_auto_pod_creation(True)
    deadline = time.time() + 5
    while time.time() < deadline:
        app.tick()
        if app.store.list_jobs()[0].status is JobStatus.SUCCEEDED:
            break
        time.sleep(0.05)
    assert app.store.list_jobs()[0].status is JobStatus.SUCCEEDED
    assert fake.calls == ["python3 job.py"]


class BlockingExecutor:
    """Registers a fake handle, then blocks until abort() is called."""

    def __init__(self):
        self.aborted = threading.Event()
        self.handle = None

    def execute(self, spec, *, on_phase, on_instance=None, on_progress=None, on_started=None):
        event = self.aborted

        class FakeHandle:
            def abort(self):
                event.set()

        self.handle = FakeHandle()
        if on_started:
            on_started(self.handle)
        on_phase("allocating")
        on_phase("provisioning")
        if on_instance:
            on_instance("pod123")
        on_phase("running")
        self.aborted.wait(timeout=10)  # abort() unblocks; then simulate a dead run
        return 1


def test_cancel_aborts_live_cpu_run_and_stays_cancelled(tmp_path):
    from orchestrator import JobStore
    from orchestrator.server import OrchestratorApp

    fake = BlockingExecutor()
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), cpu_executor=fake)
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    job = app.create_cpu_job(shape="cpu3c-2", image="python:3.12-slim", command="python3 job.py")
    deadline = time.time() + 5
    while time.time() < deadline and app.store.get_job(job.id).status is not JobStatus.RUNNING:
        app.tick()
        time.sleep(0.05)
    assert app.store.get_job(job.id).status is JobStatus.RUNNING
    assert app.cancel_job(job.id).status is JobStatus.CANCELLED
    assert fake.aborted.wait(timeout=5)  # abort reached the executor, not just the DB
    deadline = time.time() + 5
    while time.time() < deadline and job.id in app._cpu_runs:
        time.sleep(0.05)
    # The worker's failed exit must not resurrect the job as failed.
    assert app.store.get_job(job.id).status is JobStatus.CANCELLED


def test_run_handle_abort_destroys_pod_and_kills_process(monkeypatch):
    import signal as _signal
    import subprocess as _sp
    from orchestrator import executor as ex

    destroyed, killed = [], []

    class FakeProc:
        pid = 4242

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(ex.subprocess, "run",
                        lambda argv, **kw: destroyed.append(argv))
    monkeypatch.setattr(ex.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    handle = RunHandle(PodctlExecutor(podctl_bin="podctl"))
    handle.instance_id = "pod123"
    handle._proc = FakeProc()
    handle.abort()
    assert destroyed == [["podctl", "destroy", "pod123", "-y"]]
    assert killed == [(4242, _signal.SIGTERM)]


def test_failed_executor_marks_job_failed(tmp_path):
    from orchestrator import JobStore
    from orchestrator.server import OrchestratorApp

    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), cpu_executor=FakeExecutor(rc=1))
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    app.create_cpu_job(shape="cpu3c-2", image="python:3.12-slim", command="boom")
    deadline = time.time() + 5
    while time.time() < deadline:
        app.tick()
        job = app.store.list_jobs()[0]
        if job.is_terminal:
            break
        time.sleep(0.05)
    assert job.status is JobStatus.FAILED and job.exit_code == 1

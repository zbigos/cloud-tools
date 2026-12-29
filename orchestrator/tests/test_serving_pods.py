"""How agent jobs get a serving pod: assigned by hand, adopted, waited for and retired."""

from pathlib import Path

from web_client import req

from orchestrator import JobStatus, JobStore, LifetimeMode, MLJobSpec
from orchestrator.cpu_jobs.discover import ExternalPod
from orchestrator.server import DryRunBackend, OrchestratorApp


def test_manual_kickoff_assigns_pending_and_scheduler_provisions(client: tuple[OrchestratorApp, int]) -> None:
    app, port = client
    job = app.store.create_job(
        MLJobSpec(prompt="Do the thing.", model="glimmer-1.5-1.8Mctx"), owner_id="user:zbign")
    assert req(port, "POST", "/action/kickoff-pod",
                {"model": "glimmer-1.5-1.8Mctx", "shape": "gpu:NVIDIA B300 SXM6 AC",
                 "lifetime": "terminate_when_done", "max_jobs": "4"})[0] == 303
    assert app.store.get_job(job.id).pod_key == "glimmer-1.5-1.8Mctx:1"
    # scheduler stopped: pod stays provisioning
    app.tick()
    assert app.store.get_pod("glimmer-1.5-1.8Mctx:1").status.value == "provisioning"
    req(port, "POST", "/action/scheduler", {"value": "start"})
    app.tick()
    assert app.store.get_job(job.id).status is JobStatus.RUNNING
    assert app.store.get_pod("glimmer-1.5-1.8Mctx:1").status.value == "running"
    assert app.store.get_pod("glimmer-1.5-1.8Mctx:1").instance_id == "dryrun-glimmer-1.5-1.8Mctx:1"
    # finishing the job retires a TERMINATE_WHEN_DONE pod on the next tick
    app.store.update_status(job.id, JobStatus.SUCCEEDED)
    app.tick()
    assert app.store.get_pod("glimmer-1.5-1.8Mctx:1").status.value == "terminated"


def test_auto_pod_creation_only_when_allowed(tmp_path: Path) -> None:
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          discover=lambda: [ExternalPod(
                              instance_id="real-720k", name="podctl-glimmer-1.5-720kctx",
                              status="running", shape="gpu:NVIDIA A40",
                              model="glimmer-1.5-720kctx", cost_per_hr=0.59,
                              provider="runpod")])
    job = app.store.create_job(
        MLJobSpec(prompt="p", model="glimmer-1.5-720kctx"), owner_id="user:zbign")
    app.set_scheduler_running(True)
    app.tick()  # auto off: nothing happens
    assert app.store.get_job(job.id).pod_key is None
    app.set_auto_pod_creation(True)
    app.tick()  # adopts the running external pod; creates nothing
    assert app.store.get_job(job.id).pod_key == "glimmer-1.5-720kctx:1"
    assert app.store.get_job(job.id).status is JobStatus.RUNNING
    assert app.store.get_pod("glimmer-1.5-720kctx:1").instance_id == "real-720k"


def test_ml_job_waits_when_nothing_serves_its_model(tmp_path: Path) -> None:
    # No managed pod, no discovered instance: the job stays queued instead
    # of getting a fabricated pod record. Instances exist independently.
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          discover=lambda: [])
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    job = app.store.create_job(
        MLJobSpec(prompt="p", model="glimmer-1.5-720kctx"), owner_id="user:zbign")
    app.tick()
    assert app.store.get_job(job.id).pod_key is None
    assert app.store.get_job(job.id).status is JobStatus.QUEUED
    assert app.store.list_pods() == []


def test_no_terminate_pod_survives_job_completion(client: tuple[OrchestratorApp, int]) -> None:
    app, _ = client
    app.set_scheduler_running(True)
    pod = app.kick_off_pod(model="glimmer-1.5", shape="gpu:NVIDIA A40",
                           lifetime=LifetimeMode.NO_TERMINATE)
    job = app.store.create_job(MLJobSpec(prompt="chat", model="glimmer-1.5"), owner_id="user:zbign")
    app.store.assign_pod(job.id, pod.pod_key)
    app.tick()
    app.store.update_status(job.id, JobStatus.SUCCEEDED)
    app.tick()
    assert app.store.get_pod(pod.pod_key).status.value == "running"  # NO_TERMINATE stays up

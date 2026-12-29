"""How the scheduler starts agent jobs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import cast

from agent_helpers import FakeSandbox
from orchestrator.agent.backends import ScriptedBackend
from orchestrator.agent.runtime import AgentRuntime
from orchestrator.cpu_jobs.discover import ExternalPod
from orchestrator.ml import MLJobSpec
from orchestrator.pods import PodStatus
from orchestrator.schema import JobStatus, LifetimeMode
from orchestrator.server import DryRunBackend, OrchestratorApp
from orchestrator.store import JobStore


def test_scheduler_runs_ml_job_with_agent_runtime(tmp_path: Path) -> None:
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          discover=lambda: [ExternalPod(
                              instance_id="real-1", name="podctl-glimmer-1.5",
                              status="running", shape="gpu:NVIDIA A40",
                              model="glimmer-1.5", cost_per_hr=0.59, provider="runpod")])
    app.agent_runtime = AgentRuntime(
        app.store, app.router,
        backend=ScriptedBackend([json.dumps({"final": "agent did it"})]),
        transition=app._transition, notify_progress=app.notify_progress,
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    app.store.create_job(MLJobSpec(prompt="answer", model="glimmer-1.5"), owner_id="operator")
    deadline = time.time() + 5
    while time.time() < deadline:
        app.tick()
        job = app.store.list_jobs()[0]
        if job.status is JobStatus.SUCCEEDED:
            break
        time.sleep(0.05)
    assert app.store.list_jobs()[0].status is JobStatus.SUCCEEDED
    assert app.state()["agents"][0]["turns"] >= 3


def test_ml_job_adopts_running_external_pod_instead_of_creating(tmp_path: Path) -> None:

    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          discover=lambda: [ExternalPod(
                              instance_id="real-pod-1", name="podctl-glimmer-1.5-720kctx",
                              status="running", shape="gpu:NVIDIA A40",
                              model="glimmer-1.5-720kctx", cost_per_hr=0.59,
                              provider="runpod")])
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    app.store.create_job(MLJobSpec(prompt="answer", model="glimmer-1.5-720kctx"),
                         owner_id="operator")
    app.tick()
    pods = app.store.list_pods()
    assert len(pods) == 1
    assert pods[0].instance_id == "real-pod-1"
    assert pods[0].status is PodStatus.RUNNING
    assert pods[0].lifetime is LifetimeMode.NO_TERMINATE
    job = app.store.list_jobs()[0]
    assert job.pod_key == pods[0].pod_key
    assert job.instance_id == "real-pod-1"
    assert job.status is JobStatus.RUNNING


def test_scheduler_without_runtime_leaves_ml_jobs_running(tmp_path: Path) -> None:
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          discover=lambda: [ExternalPod(
                              instance_id="real-1", name="podctl-glimmer-1.5",
                              status="running", shape="gpu:NVIDIA A40",
                              model="glimmer-1.5", cost_per_hr=0.59, provider="runpod")])
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    app.store.create_job(MLJobSpec(prompt="answer", model="glimmer-1.5"), owner_id="operator")
    app.tick()
    assert app.store.list_jobs()[0].status is JobStatus.RUNNING


def test_scheduler_ml_in_flight_cap(tmp_path: Path) -> None:
    # With the default cap of 1, a second RUNNING ML job is not started
    # while the first worker is still registered.
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend())
    app._ml_workers.add("first")
    app.agent_runtime = cast(AgentRuntime, object())  # non-None: _start_ml_jobs proceeds
    app.store.create_job(MLJobSpec(prompt="a", model="glimmer-1.5"), owner_id="o")
    app.store.create_job(MLJobSpec(prompt="b", model="glimmer-1.5"), owner_id="o")
    for job in app.store.list_jobs():
        app.store.update_status(job.id, JobStatus.PROVISIONING)
        app.store.update_status(job.id, JobStatus.RUNNING)
    app._start_ml_jobs()
    assert len(app._ml_workers) == 1  # cap held; nothing new started
    app.set_max_in_flight_ml(2)
    assert app.max_in_flight_ml() == 2

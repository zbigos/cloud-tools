"""The dashboard: its tables and controls, and what pods it shows at what price."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from web_client import req

from orchestrator import JobStore, PodSpec, PodStatus
from orchestrator.catalog import shape_rate_per_hr
from orchestrator.cpu_jobs.discover import ExternalPod
from orchestrator.server import OrchestratorApp
from orchestrator.web.pages import render_dashboard


def test_dashboard_renders_tables_and_controls(client: tuple[OrchestratorApp, int]) -> None:
    _, port = client
    status, body = req(port, "GET", "/")
    assert status == 200
    text = body.decode()
    for heading in ("Orchestrator", "Pods", "Pending (queued)", "Active", "Recently finished",
                    "Kick off a pod", "Queue a new ML job"):
        assert heading in text
    status, body = req(port, "GET", "/api/state")
    assert status == 200
    state = json.loads(body)
    assert state["scheduler_running"] is False and state["auto_pod_creation"] is False
    assert state["dry_run"] is True


def test_unknown_action_is_400(client: tuple[OrchestratorApp, int]) -> None:
    _, port = client
    assert req(port, "POST", "/action/nope", {})[0] == 400
    assert req(port, "GET", "/nope")[0] == 404


def test_external_pods_shown_read_only(tmp_path: Path) -> None:
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), discover=lambda: [
        ExternalPod(instance_id="abc123", name="podctl-glimmer-1.5", status="running",
                    shape="gpu:NVIDIA A40", model="glimmer-1.5", cost_per_hr=0.59,
                    provider="runpod")])
    assert app.state()["external_pods"][0]["instance_id"] == "abc123"
    assert "(unmanaged)" in render_dashboard(app)


def test_managed_pod_not_duplicated_as_external(tmp_path: Path) -> None:
    # A provisioned managed pod also appears in podctl's list; show it once.
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), discover=lambda: [
        ExternalPod(instance_id="inst-1", name="podctl-x", status="running",
                    shape="gpu:NVIDIA A40", model="glimmer-1.5", cost_per_hr=0.59,
                    provider="runpod")])
    pod = app.store.create_pod(PodSpec(
        model="glimmer-1.5", shape="gpu:NVIDIA A40"), owner_id="user:zbign")
    app.store.attach_pod_instance(pod.pod_key, "inst-1", provider="runpod")
    state = app.state()
    assert state["external_pods"] == []
    assert state["pods"][0]["instance_id"] == "inst-1"


def test_terminated_pods_hidden_from_state_and_dashboard(client: tuple[OrchestratorApp, int]) -> None:
    app, _ = client
    pod = app.store.create_pod(
        PodSpec(model="glimmer-1.5-720kctx",
                                            shape="gpu:NVIDIA L40S"),
        owner_id="user:zbign")
    app.store.attach_pod_instance(pod.pod_key, "dryrun-x", provider="dryrun")
    app.store.update_pod_status(pod.pod_key, PodStatus.TERMINATED)
    assert all(p["pod_key"] != pod.pod_key for p in app.state()["pods"])
    assert pod.pod_key not in render_dashboard(app)
    # The record itself is kept in the DB for history.
    assert app.store.get_pod(pod.pod_key).status is PodStatus.TERMINATED


def test_pod_cost_uses_shape_rate(client: tuple[OrchestratorApp, int]) -> None:
    app, _ = client
    pod = app.store.create_pod(
        PodSpec(model="glimmer-1.5-8.7Mctx",
                                            shape="gpu:NVIDIA B300 SXM6 AC"),
        owner_id="user:zbign")
    state = app.state()
    entry = next(p for p in state["pods"] if p["pod_key"] == pod.pod_key)
    assert entry["rate_per_hr"] == 9.29
    assert entry["cost"] is not None and entry["cost"] < 0.01  # just created


def test_managed_pod_priced_from_live_instance(tmp_path: Path) -> None:
    # An adopted pod on an A40 bills $0.59/hr from when the instance
    # started, not from the catalogue (no A40 rate) or adoption time.
    started = datetime.now(timezone.utc) - timedelta(hours=2)
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), discover=lambda: [
        ExternalPod(instance_id="inst-9", name="podctl-glimmer-1.5-720kctx",
                    status="running", shape="gpu:NVIDIA A40",
                    model="glimmer-1.5-720kctx", cost_per_hr=0.59,
                    provider="runpod", created_at=started)])
    pod = app.store.create_pod(
        PodSpec(model="glimmer-1.5-720kctx",
                                            shape="gpu:NVIDIA A40"),
        owner_id="user:zbign")
    app.store.attach_pod_instance(pod.pod_key, "inst-9", provider="runpod")
    entry = next(p for p in app.state()["pods"] if p["pod_key"] == pod.pod_key)
    assert entry["rate_per_hr"] == 0.59
    assert 1.0 < entry["cost"] < 1.2  # ~2 hours at $0.59/hr


def test_shape_rate_includes_a40() -> None:
    assert shape_rate_per_hr("gpu:NVIDIA A40") == 0.59

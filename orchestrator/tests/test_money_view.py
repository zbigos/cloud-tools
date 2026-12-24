"""What the UI, cloudctl and agents are told about money, and the Terminate button."""

import json
from pathlib import Path

import pytest
from agent_helpers import Agent, call
from cpu_app import CpuApp

from orchestrator import JobStatus, JobStore, MLJobSpec, PodStatus
from orchestrator.cloudctl.main import main as cloudctl
from orchestrator.cpu_jobs.discover import ExternalPod
from orchestrator.web.pages import render_dashboard, render_ml_job
from orchestrator.cpu_jobs.podctl_client import PodctlClient, PodctlError
from orchestrator.server import OrchestratorApp


class Client(PodctlClient):
    """podctl with one running model pod."""

    def __init__(self) -> None:
        super().__init__("not-used")
        self.up = [ExternalPod("real9", "n", "running", "gpu:NVIDIA A40", "glimmer-1.5", 0.59, "runpod")]
        self.broken = False
        self.destroyed: list[str] = []

    def list_pods(self) -> list[ExternalPod]:
        if self.broken:
            raise PodctlError("podctl ls failed: 503")
        return list(self.up)

    def destroy(self, instance_id: str) -> None:
        if self.broken:
            raise PodctlError("the provider is down")
        self.destroyed.append(instance_id)


@pytest.fixture
def client() -> Client:
    return Client()


@pytest.fixture
def app(tmp_path: Path, client: Client) -> OrchestratorApp:
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), podctl=client, discovery_ttl=0)
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    return app


def _adopt(app: OrchestratorApp) -> str:
    app.store.create_job(MLJobSpec(prompt="p", model="glimmer-1.5"), owner_id="o")
    app.tick()
    return app.store.list_pods()[-1].pod_key


def test_terminate_destroys_the_real_pod(app: OrchestratorApp, client: Client) -> None:
    assert app.terminate_pod(_adopt(app)).status is PodStatus.TERMINATED
    assert client.destroyed == ["real9"]


def test_a_failed_terminate_leaves_the_pod_listed_and_says_why(app: OrchestratorApp, client: Client) -> None:
    key = _adopt(app)
    client.broken = True
    with pytest.raises(PodctlError, match="the provider is down"):
        app.terminate_pod(key)
    assert app.store.get_pod(key).status is PodStatus.RUNNING
    assert [p["pod_key"] for p in app.state()["pods"]] == [key]
    assert all(not j.is_terminal for j in app.store.list_jobs())


def test_a_terminated_record_does_not_block_adopting_the_pod_again(app: OrchestratorApp) -> None:
    first = _adopt(app)
    app.terminate_pod(first)  # the client keeps listing it: say the destroy didn't take
    assert app.state()["external_pods"][0]["instance_id"] == "real9"
    second = _adopt(app)
    assert second != first and app.store.get_pod(second).instance_id == "real9"


def test_burn_counts_pods_nobody_manages(app: OrchestratorApp) -> None:
    assert app.state()["burn_per_hr"] == 0.59
    _adopt(app)
    assert app.state()["burn_per_hr"] == 0.59  # still one pod


def test_a_failing_ls_is_shown_and_the_last_list_kept(app: OrchestratorApp, client: Client) -> None:
    assert app.state()["discovery_error"] is None
    client.broken = True
    state = app.state()
    assert "503" in state["discovery_error"] and state["external_pods"][0]["instance_id"] == "real9"
    assert "podctl ls failed" in render_dashboard(app)


def test_budget_on_the_job_page_and_in_cloudctl(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = CpuApp(tmp_path)
    agent = c.agent(budget_usd=2.5)
    child, job = c.agent(parent=agent), c.job(parent=agent)
    c.tick_until(lambda: c.store.get_job(job.id).is_terminal and not c.app.ledger.open_runs())
    assert "$2.50 for CPU pods" in render_ml_job(c.app, agent.id)

    db = ["--db", str(c.store.path)]
    assert cloudctl([*db, "show", job.id]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["budget"]["total_usd"] == 2.5 and shown["stops_at"] is None
    assert cloudctl([*db, "budget", agent.id, "4"]) == 0
    assert "$4.00 budget" in capsys.readouterr().out
    assert cloudctl([*db, "budget", child.id, "9"]) == 2 and agent.id in capsys.readouterr().err
    assert cloudctl([*db, "budget", agent.id, "-1"]) == 2
    assert cloudctl([*db, "settings", "launch_batch", "99"]) == 2


def test_agents_are_told_their_budget_and_the_stop_time(tmp_path: Path) -> None:
    agent = Agent(tmp_path)
    job = agent.job()
    spec = {"shape": "cpu3c-2", "image": "i", "command": "c"}
    results, _ = agent.run(job, call("spawn_cpu_job", spec=spec),
                           call("spawn_cpu_job", spec={**spec, "lifetime": "no_terminate"}),
                           call("spawn_ml_job", spec={"prompt": "p", "model": "m", "budget_usd": 100}))
    assert results[0]["budget"] == {"total_usd": 5.0, "spent_usd": 0.0, "remaining_usd": 5.0}
    assert results[0]["stops_at"] is None  # not started yet
    assert "only for the operator" in results[1]["error"] and "budget_usd" in results[2]["error"]
    child = agent.store.children(job.id)
    assert len(child) == 1

    c = CpuApp(tmp_path)
    c.podctl.hold("running")
    c.tick_to(child[0], JobStatus.RUNNING)
    status, _ = agent.run(agent.store.reopen(job.id), call("job_status", job_id=child[0].id))
    assert status[-1]["stops_at"] and status[-1]["budget"]["total_usd"] == 5.0
    c.podctl.release("running")
    c.tick_until(lambda: not c.app.ledger.open_runs())


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf"), "5", True])
def test_budget_must_be_a_positive_amount(budget: object) -> None:
    with pytest.raises(ValueError, match="budget_usd"):
        MLJobSpec(prompt="p", model="m", budget_usd=budget)  # type: ignore[arg-type]

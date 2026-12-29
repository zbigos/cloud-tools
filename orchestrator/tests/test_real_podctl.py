"""The daemon against the actual ``podctl`` command, on podctl's offline provider.

Checks that the two packages agree on flags, events and JSON. There is no SSH server, so
the job never gets past waiting for one.
"""

import json
import shutil
import socket
import time
from pathlib import Path

import pytest

from orchestrator import CPUJobSpec, JobStatus, JobStore, MLJobSpec
from orchestrator.cpu_jobs.executor import PodctlExecutor
from orchestrator.server import OrchestratorApp

pytestmark = pytest.mark.skipif(shutil.which("podctl") is None, reason="needs podctl installed")


def test_launch_shorten_and_cancel_with_the_real_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]
    (tmp_path / "id.pub").write_text("ssh-ed25519 AAAA test")
    (tmp_path / "config.toml").write_text(
        f'default_provider = "fake"\n[providers.fake]\nstate_file = "{tmp_path}/pods.json"\n'
        f'ssh_private_key = "{tmp_path}/id"\nssh_host = "127.0.0.1"\nssh_port = {closed_port}\nmax_cost_per_hr = 1\n')
    monkeypatch.setenv("PODCTL_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("FAKE_READ_KEY", "r")
    monkeypatch.setenv("FAKE_WRITE_KEY", "w")
    store = JobStore(tmp_path / "db" / "jobs.db")
    app = OrchestratorApp(store, cpu_executor=PodctlExecutor(), discovery_ttl=0)
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    agent = store.create_job(MLJobSpec(prompt="p", model="m", budget_usd=3), owner_id="o")

    def spawn() -> str:
        return store.create_job(CPUJobSpec(shape="cpu-2-4", image="i", command="true", env={"A": "b"}),
                                owner_id="o", parent_job_id=agent.id).id

    def tick_until_provisioning(job_id: str) -> None:
        deadline = time.monotonic() + 30
        while store.get_job(job_id).status is not JobStatus.PROVISIONING:
            assert time.monotonic() < deadline, store.get_job(job_id)
            app.tick()
            time.sleep(0.05)

    first = spawn()
    tick_until_provisioning(first)
    second = spawn()  # needs the first one's deadline halved: podctl extend --until
    tick_until_provisioning(second)
    runs = {r.job_id: r for r in app.ledger.open_runs()}
    held = {p.instance_id: p.stop_at for p in app.podctl.list_pods()}
    assert {r.instance_id: r.stop_at for r in runs.values()} == held
    a, b = runs[first].stop_at, runs[second].stop_at
    assert a and b and abs((a - b).total_seconds()) < 60

    app.cancel_job(first)
    app.cancel_job(second)
    deadline = time.monotonic() + 30
    while app.ledger.open_runs():
        assert time.monotonic() < deadline
        app.tick()
        time.sleep(0.05)
    assert json.loads((tmp_path / "pods.json").read_text()) == []

"""An app whose CPU jobs run through :class:`~fake_podctl.FakePodctl`."""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fake_podctl import FakePodctl

from orchestrator import CPUJobSpec, Job, JobStatus, JobStore, MLJobSpec
from orchestrator.cpu_jobs.executor import PodctlExecutor
from orchestrator.server import OrchestratorApp


class CpuApp:
    def __init__(self, tmp_path: Path, **behaviour: object) -> None:
        self.podctl = FakePodctl(tmp_path / "cloud", **behaviour)
        self.store = JobStore(tmp_path / "db" / "jobs.db")
        self.app = self.restart()
        self.app.set_scheduler_running(True)
        self.app.set_auto_pod_creation(True)

    def restart(self) -> OrchestratorApp:
        """A new daemon on the same database, as after a crash."""
        self.app = OrchestratorApp(self.store, cpu_executor=PodctlExecutor(podctl_bin=self.podctl.bin),
                                   discovery_ttl=0.0)
        return self.app

    def job(self, parent: Job | None = None, **spec: Any) -> Job:
        fields = {"shape": "cpu3c-2", "image": "i", "command": "c", **spec}
        return self.store.create_job(CPUJobSpec(**fields), owner_id="o", parent_job_id=parent.id if parent else None)

    def agent(self, budget_usd: float | None = None, parent: Job | None = None) -> Job:
        return self.store.create_job(MLJobSpec(prompt="p", model="m", budget_usd=budget_usd), owner_id="o",
                                     parent_job_id=parent.id if parent else None)

    def status(self, job: Job) -> JobStatus:
        return self.store.get_job(job.id).status

    def error(self, job: Job) -> str:
        return self.store.get_job(job.id).error or ""

    def tick_until(self, done: Callable[[], object], timeout: float = 10.0) -> None:
        """Tick until ``done()`` is true, or fail."""
        deadline = time.monotonic() + timeout
        while True:
            self.app.tick()
            if done():
                return
            assert time.monotonic() < deadline, f"timed out; jobs: {self.store.list_jobs()}"
            time.sleep(0.01)

    def tick_to(self, job: Job, status: JobStatus) -> None:
        self.tick_until(lambda: self.status(job) is status)

    def settled(self) -> bool:
        """Every job is over and every pod is accounted for."""
        return all(j.is_terminal for j in self.store.list_jobs()) and not self.app.ledger.open_runs()

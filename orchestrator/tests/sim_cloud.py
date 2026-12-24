"""A simulated cloud with its own clock, for tests about money.

No processes and no waiting: podctl's side of a run directory (lock, events) is played by
this module. After every provider call and every step of time it checks the budget rule
against the deadlines the *provider* holds.
"""

import fcntl
import json
import os
import sqlite3
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from orchestrator import CPUJobSpec, Job, JobStatus, JobStore, MLJobSpec
from orchestrator.cpu_jobs.discover import ExternalPod
from orchestrator.cpu_jobs.executor import PodctlExecutor
from orchestrator.cpu_jobs.podctl_client import PodctlClient, PodctlError
from orchestrator.cpu_jobs.run_dir import RunDir
from orchestrator.server import OrchestratorApp


@dataclass
class SimPod:
    id: str
    job_id: str
    name: str
    rate: float
    started: datetime
    stop_at: datetime
    ended: datetime | None = None


class SimCloud(PodctlClient):
    def __init__(self, prices: dict[str, float | None], budget: float) -> None:
        super().__init__("not-used")
        self.prices = prices
        self.budget: float | None = budget
        self.now = datetime(2026, 12, 23, tzinfo=timezone.utc)
        self.real_rates: dict[str, float] = {}
        self.pods: list[SimPod] = []
        self.calls: list[tuple[str, str]] = []  # (command, pod or shape); launches not included
        self.failing: set[str] = set()

    # -- the client the daemon uses
    def _call(self, command: str, target: str) -> None:
        self.calls.append((command, target))
        if command in self.failing:
            raise PodctlError(f"{command} is down")

    def price(self, shape: str, *, spot: bool = False) -> float | None:
        self._call("price", shape)
        return self.prices[shape]

    def set_deadline(self, instance_id: str, at: datetime) -> datetime:
        self._call("extend", instance_id)
        pod = next(p for p in self.pods if p.id == instance_id)
        assert pod.ended is None and at > self.now, "moved the deadline of a pod that is gone"
        pod.stop_at = at
        self.check()
        return at

    def destroy(self, instance_id: str) -> None:
        self._call("destroy", instance_id)
        next(p for p in self.pods if p.id == instance_id).ended = self.now

    def list_pods(self) -> list[ExternalPod]:
        self._call("ls", "")
        return [ExternalPod(p.id, p.name, "running", "s", None, p.rate, "runpod", p.started, p.stop_at)
                for p in self.pods if p.ended is None]

    def count(self, command: str) -> int:
        return sum(c == command for c, _ in self.calls)

    # -- the rule
    def committed(self) -> float:
        """What will have been spent if the scheduler dies right now."""
        return sum(p.rate * ((p.ended or p.stop_at) - p.started).total_seconds() / 3600 for p in self.pods)

    def check(self) -> None:
        assert self.budget is None or self.committed() <= self.budget + 1e-6, (
            f"${self.committed():.4f} committed of ${self.budget}")


@dataclass
class SimProcess:
    pid: int = 2 ** 30

    def poll(self) -> None:
        return None


@dataclass
class Sim:
    """The scheduler on a simulated cloud."""

    tmp_path: Path
    monkeypatch: pytest.MonkeyPatch
    prices: dict[str, float | None]
    budget: float = 10.0
    locks: dict[str, int] = field(default_factory=dict)

    TICK = timedelta(seconds=5)

    def __post_init__(self) -> None:
        self.cloud = SimCloud(self.prices, self.budget)
        self.store = JobStore(self.tmp_path / "jobs.db")

        # One thread, so one connection will do: opening one per query dominates otherwise.
        conn = sqlite3.connect(self.store.path)
        conn.row_factory = sqlite3.Row
        self.monkeypatch.setattr(self.store, "_connect", lambda: nullcontext(conn))

        def start(directory: RunDir, argv: Sequence[str], *, pod_name: str, attempt: int) -> SimProcess:
            return self._start(directory, argv, pod_name, attempt)

        self.monkeypatch.setattr(RunDir, "start", start)
        self.app = self.restart()
        self.app.set_scheduler_running(True)
        self.app.set_auto_pod_creation(True)
        self.agent = self.store.create_job(MLJobSpec(prompt="p", model="m", budget_usd=self.budget), owner_id="o")

    def restart(self) -> OrchestratorApp:
        self.app = OrchestratorApp(self.store, cpu_executor=PodctlExecutor(client=self.cloud),
                                   clock=lambda: self.cloud.now, discovery_ttl=1e9)
        return self.app

    def job(self, shape: str, parent: Job | None = None, **spec: Any) -> Job:
        return self.store.create_job(CPUJobSpec(shape=shape, image="i", command="c", **spec), owner_id="o",
                                     parent_job_id=(parent or self.agent).id)

    # -- podctl's side
    def _start(self, directory: RunDir, argv: Sequence[str], pod_name: str, attempt: int) -> SimProcess:
        directory.path.mkdir(parents=True, exist_ok=True)
        (directory.path / "launch.json").write_text(json.dumps(
            {"argv": list(argv), "pod_name": pod_name, "attempt": attempt}))
        (directory.path / "events.jsonl").write_text("")
        job_id, option = directory.path.name, dict(zip(argv, argv[1:]))
        self.locks[job_id] = os.open(directory.path / "lock", os.O_RDWR | os.O_CREAT)
        fcntl.flock(self.locks[job_id], fcntl.LOCK_EX)
        shape, rate = option["--shape"], self.prices[option["--shape"]] or 0.0
        self._emit(job_id, "started", pid=SimProcess.pid)
        self._emit(job_id, "creating", name=pod_name)
        started, self.cloud.now = self.cloud.now, self.cloud.now + timedelta(seconds=2)  # the create call
        rate = self.cloud.real_rates.get(shape, rate)
        stop_at = self.cloud.now + timedelta(seconds=float(option["--max-runtime"].rstrip("s")))
        pod = SimPod(f"pod{len(self.cloud.pods)}", job_id, pod_name, rate, started, stop_at)
        self.cloud.pods.append(pod)
        self._emit(job_id, "created", id=pod.id, name=pod_name, shape=shape, cost_per_hr=rate,
                   stop_at=stop_at.isoformat())
        self._emit(job_id, "running")
        self.cloud.check()
        return SimProcess()

    def _emit(self, job_id: str, event: str, **fields: object) -> None:
        with (self.tmp_path / "runs" / job_id / "events.jsonl").open("a") as f:
            f.write(json.dumps({"event": event, "ts": self.cloud.now.isoformat(), **fields}) + "\n")

    def _end(self, pod: SimPod, at: datetime, rc: int) -> None:
        pod.ended = at
        self._emit(pod.job_id, "exit", rc=rc)
        self._emit(pod.job_id, "destroyed", id=pod.id)
        self._emit(pod.job_id, "finished", rc=rc)
        os.close(self.locks.pop(pod.job_id))

    def finish(self, job: Job) -> None:
        """The job's command ends by itself, and podctl destroys the pod."""
        self._end(self.pod(job), self.cloud.now, rc=0)

    # -- time
    def advance(self, span: timedelta) -> None:
        """Let time pass. Long spans are ticked more coarsely than in real life: it's
        faster, and harder on the scheduler."""
        end, step = self.cloud.now + span, max(self.TICK, min(timedelta(minutes=2), span / 60))
        while self.cloud.now < end:
            self._tick(step)

    def tick(self, count: int = 1) -> None:
        for _ in range(count):
            self._tick(self.TICK)

    def _tick(self, step: timedelta) -> None:
        self.cloud.now += step
        for pod in self.cloud.pods:  # the provider stops pods at their deadline
            if pod.ended is None and pod.stop_at <= self.cloud.now:
                self._end(pod, pod.stop_at, rc=255)
        self.cloud.check()
        self.app.tick()
        self.cloud.check()

    # -- questions
    def pod(self, job: Job) -> SimPod:
        return [p for p in self.cloud.pods if p.job_id == job.id][-1]

    def running(self, job: Job) -> bool:
        return any(p.job_id == job.id and p.ended is None for p in self.cloud.pods)

    def left(self, job: Job) -> timedelta:
        """Time until the deadline the provider holds."""
        return self.pod(job).stop_at - self.cloud.now

    def status(self, job: Job) -> JobStatus:
        return self.store.get_job(job.id).status

    def error(self, job: Job) -> str:
        return self.store.get_job(job.id).error or ""

    def note(self, job: Job) -> str:
        run = self.app.ledger.get(job.id)
        return (run.note if run else None) or ""

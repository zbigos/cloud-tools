"""The real daemon as a subprocess, to be killed and restarted."""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from fake_podctl import FakePodctl

from orchestrator import CPUJobSpec, Job, JobStatus, JobStore
from orchestrator.heartbeat import TICK_KEY, DaemonInfo, current_daemon
from orchestrator.money.ledger import Ledger
from orchestrator.server import AUTO_POD_KEY, SCHEDULER_KEY

SRC = Path(__file__).resolve().parents[1] / "src"


def wait_until(done: Callable[[], object], timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


class Daemon:
    def __init__(self, tmp_path: Path, *options: str) -> None:
        self.dir = tmp_path
        self.podctl = FakePodctl(tmp_path / "cloud")
        self.store = JobStore(tmp_path / "jobs.db")
        self.store.set_setting(SCHEDULER_KEY, "1")
        self.store.set_setting(AUTO_POD_KEY, "1")
        self.ledger = Ledger(self.store)
        self.options = options
        self.process: subprocess.Popen[bytes] | None = None
        self.log = tmp_path / "daemon.log"

    def command(self) -> list[str]:
        return [sys.executable, "-m", "orchestrator", "--db", str(self.store.path), "--port", "0", "--tick", "0.05",
                "--cpu-executor", "--podctl", self.podctl.bin, "--agents-dir", str(self.dir / "agents"), *self.options]

    def env(self) -> dict[str, str]:
        return {**os.environ, "HOME": str(self.dir), "PYTHONPATH": str(SRC)}

    def start(self) -> None:
        before = self.info()
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(self.command(), stdout=log, stderr=log, env=self.env())
        wait_until(lambda: self.info() != before)

    def info(self) -> DaemonInfo | None:
        return current_daemon(self.store)

    def ticked(self) -> bool:
        info = self.info()
        return info is not None and (self.store.get_setting(TICK_KEY) or "") > info["started_at"]

    def kill(self, signum: int = signal.SIGKILL) -> int:
        assert self.process
        self.process.send_signal(signum)
        return self.process.wait(timeout=10)

    def cloudctl(self, *args: str) -> "subprocess.CompletedProcess[str]":
        return subprocess.run([sys.executable, "-m", "orchestrator.cloudctl.main", "--db", str(self.store.path), *args],
                              capture_output=True, text=True, env=self.env(), timeout=60)

    def job(self) -> Job:
        return self.store.create_job(CPUJobSpec(shape="cpu3c-2", image="i", command="c"), owner_id="o")

    def status(self, job: Job) -> JobStatus:
        return self.store.get_job(job.id).status

    def settled(self) -> bool:
        return all(j.is_terminal for j in self.store.list_jobs()) and not self.ledger.open_runs()

"""Shared by the agent tests: scripted agents without the real sandbox."""

import json
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from orchestrator import Job, JobStore, MLContext, MLJobSpec
from orchestrator.agent import AgentRuntime, ExecResult, ScriptedBackend, StageContext
from orchestrator.agent.backends import ChatBackend
from orchestrator.notifications import Router

FINAL = json.dumps({"final": "done"})

Prepare = Callable[[Job, Path], StageContext | None]


class FakeSandbox:
    """Runs commands in the workspace, unconfined: the host-side code is under test.
    test_sandbox.py tests the confinement against the real bwrap backend."""

    def __init__(self, workspace: Path | str,
                 ro_binds: Iterable[tuple[Path | str, str]] = ()) -> None:
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def exec(self, command: str, *, timeout_s: float = 60.0) -> ExecResult:
        try:
            r = subprocess.run(["sh", "-c", command], cwd=self.workspace,
                               capture_output=True, text=True, timeout=timeout_s)
            return ExecResult(r.returncode, r.stdout, r.stderr)
        except subprocess.TimeoutExpired:
            return ExecResult(-1, "", "", timed_out=True)


def make_runtime(store: JobStore, backend: ChatBackend, tmp_path: Path, **kw: Any) -> AgentRuntime:
    """A runtime whose agents work in ``tmp_path / "agents"``, with no scheduler around it."""
    return AgentRuntime(store, Router(store), backend=backend, sandbox_factory=FakeSandbox,
                        agents_root=tmp_path / "agents", **kw)


def scripted_runtime(tmp_path: Path, replies: list[str],
                     **kw: Any) -> tuple[JobStore, ScriptedBackend, AgentRuntime]:
    """A new store and a runtime that replays ``replies``. The list may still be changed later."""
    store = JobStore(tmp_path / "jobs.db")
    backend = ScriptedBackend(replies)
    return store, backend, make_runtime(store, backend, tmp_path, **kw)


def ml_job(store: JobStore, **kw: Any) -> Job:
    return store.create_job(MLJobSpec(prompt="do a thing", model="glimmer-1.5", **kw),
                            owner_id="operator")


def call(tool: str, **args: Any) -> str:
    return json.dumps({"tool": tool, "args": args})


class Agent:
    """One store, plus agents that replay scripted replies against it."""

    def __init__(self, tmp_path: Path) -> None:
        self.store = JobStore(tmp_path / "db" / "jobs.db")
        self.root = tmp_path / "agents"

    def job(self, parent: Job | None = None, allowed_tools: tuple[str, ...] = (),
            context: MLContext | None = None) -> Job:
        spec = MLJobSpec(prompt="p", model="m", allowed_tools=allowed_tools,
                         context=context or MLContext())
        return self.store.create_job(spec, owner_id="o", parent_job_id=parent.id if parent else None)

    def workspace(self, job: Job) -> Path:
        path = self.root / job.id / "workspace"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def run(self, job: Job, *replies: str,
            prepare: Prepare | None = None) -> tuple[list[dict[str, Any]], ScriptedBackend]:
        """Run the job; returns its tool results, and the backend with what was sent."""
        backend = ScriptedBackend([*replies, FINAL])
        AgentRuntime(self.store, Router(self.store), backend=backend, sandbox_factory=FakeSandbox,
                     agents_root=self.root, prepare=prepare).run(job.id)
        messages = self.store.get_ml_context(job.id).messages
        return [json.loads(m.content) for m in messages if m.role == "tool"], backend

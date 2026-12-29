"""The ML-agent runtime: drive a model against a sealed sandbox.

An ML job is run by :class:`AgentRuntime`, which loops over a
:class:`ChatBackend` (the model) and dispatches the single JSON action the
model emits each turn:

``{"tool": "exec", "args": {...}}`` or ``{"final": "..."}``

The model never touches the host directly. File reads/writes and commands
happen inside a :class:`~orchestrator.agent.sandbox.Sandbox` (bubblewrap by
default: workspace-only writable, no network). Everything else an agent can
do is a tool that runs on the host, see ``tools/``.

Every turn is persisted to the job's versioned ML context, so a crashed or
cancelled run can be resumed from the last persisted message instead of
starting over.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

from ..data_dir import default_agents_root
from ..ml import ChatMessage, MLJobSpec
from ..notifications import Router
from ..schema import Job, JobKind, JobStatus
from ..store import JobStore
from .backends import ChatBackend
from .prompt_builder import build_system_prompt
from .protocol import extract_json, find_loop, parse_error_hint, truncate
from .resume import AgentSession
from .sandbox import BwrapSandbox, Sandbox
from .stuck import (MAX_CONSECUTIVE_LOOPS, MAX_CONSECUTIVE_PARSE_FAILURES, RepeatGuard,
                    loop_feedback)
from .tools.context import StageContext, ToolContext
from .tools.dispatch import dispatch
from .tools.jobs import collect_child_outputs
from .tools.registry import TOOL_NAMES
from .turn_log import record_turn
from .wire import wire_messages


class AgentRuntime:
    """Runs ML jobs: model turns <-> sandbox tools <-> orchestrator.

    One runtime serves the whole daemon. The scheduler calls :meth:`run` in a thread of its
    own for every job, so nothing about a single run is kept on the instance.
    """

    def __init__(self, store: JobStore, router: Router, *, backend: ChatBackend,
                 transition: Callable[..., Job] | None = None,
                 notify_progress: Callable[[str, float], Job] | None = None,
                 sandbox_factory: Callable[..., Sandbox] | None = None,
                 agents_root: Path | str | None = None,
                 default_timeout_s: float = 60.0,
                 prepare: Callable[[Job, Path], StageContext | None] | None = None,
                 tool_python: str | None = None,
                 ) -> None:
        self.store = store
        self.router = router
        self.backend = backend
        # Status moves go through the app when available so notifications fire;
        # tests pass a thin store-only wrapper.
        self._transition = transition or (lambda jid, st, **kw: store.update_status(jid, st, **kw))
        self._notify_progress = notify_progress or (
            lambda jid, pct: store.set_progress(jid, pct))
        self._sandbox_factory = sandbox_factory or BwrapSandbox
        self.agents_root = Path(agents_root) if agents_root else default_agents_root()
        self.default_timeout_s = default_timeout_s
        # Optional staging hook: called once per run with (job, workspace)
        # before the loop. It may copy inputs into the workspace and
        # returns a StageContext for the structured tools.
        self._prepare = prepare
        self._tool_python = tool_python or sys.executable

    # -- main loop -----------------------------------------------------------

    def run(self, job_id: str) -> Job:
        """Work on the job until it has succeeded, failed or been cancelled; returns its last state.

        Goes on from the stored conversation if there is one. What goes wrong with the model or
        while staging fails the job instead of raising. ``ValueError`` if it is not an ML job.
        """
        job = self.store.get_job(job_id)
        if job.kind is not JobKind.ML:
            raise ValueError(f"job {job_id} is a {job.kind.value} job; only ML jobs run here")
        job = self._ensure_running(job)
        self._start_conversation(job)
        session = AgentSession(self.store, job_id)  # settles whatever an interrupted run left open
        if session.final is not None:
            self._finish(job, session.final)
            return self.store.get_job(job_id)

        workspace = self.agents_root / job_id / "workspace"
        stage = StageContext()
        if self._prepare is not None:
            try:
                prepared = self._prepare(job, workspace)
            except Exception as e:  # staging failure must not kill the run silently
                return self._fail(job, f"prepare failed: {e}")
            if prepared is not None:
                stage = prepared
        sandbox = self._sandbox_factory(workspace, ro_binds=stage.ro_binds)
        return self._take_turns(job_id, session, sandbox, stage)

    def _start_conversation(self, job: Job) -> None:
        """Store the system prompt and the task, unless an earlier run already did."""
        if self.store.get_ml_context(job.id).messages:
            return
        spec = _agent_spec(job)
        # The built-in prompt lists only the tools this job may use: others waste turns.
        system = spec.system_prompt or build_system_prompt(
            spec.allowed_tools or None,
            max_trajectory_attachments=spec.max_trajectory_attachments,
            variant=spec.prompt_variant)
        self.store.append_message(job.id, ChatMessage("system", system))
        self.store.append_message(job.id, ChatMessage("user", spec.prompt))

    def _take_turns(self, job_id: str, session: AgentSession, sandbox: Sandbox,
                    stage: StageContext) -> Job:
        """Ask the model and run its action, until the job ends one way or another."""
        parse_failures = 0
        loop_failures = 0
        repeats = RepeatGuard()
        while True:
            # Re-read the spec each turn so an operator can adjust it
            # (e.g. raise max_turns) on a job that is already running.
            job = self.store.get_job(job_id)
            spec = _agent_spec(job)
            if session.is_over(job):
                return job
            if spec.max_turns is not None and session.turns_counted >= spec.max_turns:
                return self._fail(job, f"max_turns ({spec.max_turns}) exceeded")
            history = self.store.get_ml_context(job_id).messages
            try:
                reply_obj = self.backend.complete(
                    wire_messages(self.store, job, sandbox.workspace, history),
                    model=spec.model, job_id=job_id)
            except Exception as e:  # backend down, script exhausted, ...
                return self._fail(job, f"chat backend error: {e}")
            session.turn = turn = session.turn + 1
            job = self.store.get_job(job_id)
            if session.is_over(job):  # cancelled while the model was thinking: don't act on it
                return job
            reply = reply_obj.content
            loop = find_loop(reply)
            if loop is not None:
                # Discard before parsing: a looping reply is a symptom,
                # not an action. The raw reply stays in the trace only.
                loop_failures += 1
                record_turn(self.store, job_id, turn, reply_obj, action=None)
                if loop_failures >= MAX_CONSECUTIVE_LOOPS:
                    return self._fail(
                        job, f"{loop_failures} consecutive looping replies "
                             f"(last: {loop['unit']!r} x{loop['count']}); "
                             "see ctx.state['trace'] for the raw replies")
                marker, nudge = loop_feedback(loop)
                self.store.append_message(job_id, ChatMessage("assistant", marker))
                self.store.append_message(job_id, ChatMessage("tool", nudge, name="loop"))
                continue
            try:
                action = extract_json(reply)
            except ValueError:
                # Store a marker, not the raw reply: the model imitates the
                # control tokens and prompt echoes in it. The raw reply and
                # its reasoning are in the trace (ctx.state["trace"]).
                parse_failures += 1
                record_turn(self.store, job_id, turn, reply_obj, action=None)
                if parse_failures >= MAX_CONSECUTIVE_PARSE_FAILURES:
                    return self._fail(
                        job, f"{parse_failures} consecutive unparseable replies; "
                             "see ctx.state['trace'] for the raw replies")
                self.store.append_message(job_id, ChatMessage(
                    "assistant", "[reply discarded: not a single JSON action]"))
                self.store.append_message(job_id, ChatMessage(
                    "tool", f"error: {parse_error_hint(reply)}", name="parse"))
                continue
            parse_failures = 0
            loop_failures = 0
            record_turn(self.store, job_id, turn, reply_obj, action=action)
            # Store the canonical action, not the raw reply (see above).
            # ensure_ascii=False keeps Polish diacritics readable in the
            # stored history and on the job page.
            self.store.append_message(job_id, ChatMessage(
                "assistant", json.dumps(action, default=str, ensure_ascii=False)))
            if "final" in action:
                self._finish(job, str(action["final"]))
                return self.store.get_job(job_id)
            tool, args = str(action["tool"]), action.get("args")
            result = repeats.refusal(self.store, job, action)
            if result is None:
                result = dispatch(self._tool_context(job, sandbox, stage), tool,
                                  args if isinstance(args, dict) else {})
            self.store.append_message(job_id, ChatMessage(
                "tool", truncate(json.dumps(result, default=str, ensure_ascii=False)), name=tool))

    # -- helpers -------------------------------------------------------------

    def _tool_context(self, job: Job, sandbox: Sandbox, stage: StageContext) -> ToolContext:
        return ToolContext(
            store=self.store, job=job, sandbox=sandbox, stage=stage, router=self.router,
            notify_progress=self._notify_progress, exec_timeout_s=self.default_timeout_s,
            python=self._tool_python, known_tools=TOOL_NAMES)

    def _ensure_running(self, job: Job) -> Job:
        """Advance a queued/provisioning job to RUNNING along legal edges.

        The scheduler normally does this when a pod is up; doing it here
        too makes ``run()`` safe to call directly (tests, resume scripts).
        """
        advance = {JobStatus.QUEUED: JobStatus.PROVISIONING,
                   JobStatus.PROVISIONING: JobStatus.RUNNING,
                   JobStatus.ALLOCATING: JobStatus.PROVISIONING}
        while job.status in advance:
            job = self._transition(job.id, advance[job.status])
        return job

    def _fail(self, job: Job, error: str) -> Job:
        """Mark the job failed, unless it has already ended."""
        job = self.store.get_job(job.id)
        if job.is_terminal:  # cancelled meanwhile
            return job
        ctx = self.store.get_ml_context(job.id)
        ctx.summary = f"FAILED: {error}"
        self.store.set_ml_context(job.id, ctx)
        return self._transition(job.id, JobStatus.FAILED, error=error)

    def _finish(self, job: Job, summary: str) -> None:
        """Hand the files to the parent agent first, so they are there when it sees the success."""
        ctx = self.store.get_ml_context(job.id)
        ctx.summary = summary
        self.store.set_ml_context(job.id, ctx)
        collect_child_outputs(self.store, self.agents_root, job)
        self._transition(job.id, JobStatus.SUCCEEDED)


def _agent_spec(job: Job) -> MLJobSpec:
    assert isinstance(job.spec, MLJobSpec)  # run() refuses any other job
    return job.spec

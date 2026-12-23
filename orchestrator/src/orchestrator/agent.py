"""The ML-agent runtime: drive a model against a sealed sandbox.

An ML job is run by :class:`AgentRuntime`, which loops over a
:class:`ChatBackend` (the model) and dispatches the single JSON action the
model emits each turn:

``{"tool": "exec", "args": {...}}`` or ``{"final": "..."}``

The model never touches the host directly. File reads/writes and commands
happen inside a :class:`~orchestrator.sandbox.Sandbox` (bubblewrap by
default: workspace-only writable, no network). Orchestrator contact goes
through tools, not sockets:

- ``report_status`` -- a status report for the orchestrator UI and the
  notification layer (optionally with a ``progress_pct``);
- ``send_message`` -- a message to the operator, delivered as a
  notification;
- ``spawn_cpu_job`` -- a validated :class:`~orchestrator.cpu.CPUJobSpec`
  JSON, created as a child job of the ML job (the scheduler dispatches it
  through the normal CPU path);
- ``spawn_ml_job`` -- a validated :class:`~orchestrator.ml.MLJobSpec`
  JSON, created as a child ML job (the scheduler dispatches it like any
  other ML job, on a pod serving its ``model``);
- ``job_status`` -- poll one of this job's children.

Every turn is persisted to the job's versioned ML context, so a crashed or
cancelled run can be resumed from the last persisted message instead of
starting over. The runtime is backend-agnostic: ``HttpChatBackend`` talks
OpenAI-compatible chat completions (llama-server via ``podctl model
tunnel``), ``ScriptedBackend`` replays canned replies for tests and local
demos.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import run_totals, system_prompts
from .agent_backends import (BackendReply, ChatBackend, HttpChatBackend,  # noqa: F401
                             ScriptedBackend)
from .agent_files import read_file, write_file
from .agent_loops import detect_fuzzy_loop as _detect_fuzzy_loop  # noqa: F401
from .agent_loops import detect_loop as _detect_loop  # noqa: F401
from .agent_protocol import extract_json as _extract_json
from .agent_protocol import find_loop, truncate
from .agent_protocol import parse_error_hint as _parse_error_hint
from .agent_review import crosscheck_promotions, find_uncertain
from .agent_spawn import (TOOL_ALIASES, canonical_tools, collect_child_outputs, is_open_poll,
                          job_status, spawn_cpu_job, spawn_ml_job)
from .agent_traces import read_trace
from .data_dir import default_agents_root
from .ml import ChatMessage
from .notifications import Event, Router
from .paths import find_escaping_link, is_plain_name, resolve_guest, resolve_inside
from .sandbox import BwrapSandbox, ExecResult, Sandbox
from .schema import Job, JobKind, JobStatus
from .store import JobStore

# Per-job image pool: the agent manages up to this many images at
# once (see _tool_read_image / _tool_evict_image). Only pooled images
# are sent as data URIs on the wire (see _wire_messages).
IMAGE_POOL_SIZE = 10

# Consecutive unparseable replies before the run fails fast. A model
# echoing its prompt or emitting the wrong JSON shape does not recover
# by being told the same hint 24 times (measured on cookbook jobs).
MAX_CONSECUTIVE_PARSE_FAILURES = 3

# Consecutive loop-detected replies before the run fails fast. Loop
# detection is runtime-enforced (see agent_loops.py), not a prompt plea:
# the model was observed spiralling on a repeated word for a whole turn
# despite an anti-loop rule in the prompt.
MAX_CONSECUTIVE_LOOPS = 3
# Same action (tool + args) dispatched this many times in a row is a
# loop too -- the tool result already told it the call failed/changed
# nothing. The third identical call is refused with a nudge.
MAX_IDENTICAL_CALL_STREAK = 3

# System prompt, assembled from per-tool docs so the runtime only
# advertises the tools a job actually has (``allowed_tools``) -- a
# prompt listing tools that will be rejected teaches agents to waste
# turns trying them. ``DEFAULT_SYSTEM_PROMPT`` is the all-tools form.
_SYSTEM_HEAD = """You are an autonomous agent working inside a sealed local sandbox.

Your whole reply each turn is exactly ONE JSON object -- one message, no
prose, no commentary, nothing before or after it:
    {"tool": "<name>", "args": {...}}   to use a tool
    {"final": "<summary>"}             when the task is complete
Format discipline: never write chat-template markers -- no
"to=self", "to=commentary", "< |start|>", "< |message|>" or
"< |eom|>" -- and never emit bare JSON arguments such as
{"path": "..."} on their own. Always wrap the arguments as
{"tool": "<name>", "args": {...}}. One reply, one JSON object.
If a tool errors, read the error and adapt; do not repeat a failing call unchanged.

JSON rules that bite:
- String values must escape newlines as \\n (backslash-n). A literal line
  break inside a string value makes the JSON invalid and the reply is discarded.
- Paths are relative to /workspace: use "raytracer.py", never
  "/workspace/raytracer.py".

Tools (args are exact, and these are ALL the tools you may use):"""

_SYSTEM_TAIL = """Environment: /workspace is writable, everything else is read-only, and
you have NO internet access. Do not try to install packages or reach
the network.

Finish only with {"final": ...} once the work is verified, not merely attempted."""

_TOOL_DOCS: dict[str, str] = {
    "write_file": """write_file {"path": ..., "content": ..., "append": false} -- writes a
  file under /workspace (overwrites by default; pass "append": true to
  add to an existing file). One-shot or appends cost the same history;
  a truncated write keeps a valid prefix you can read back and extend.""",
    "read_file": """read_file {"path": ..., "start_line": N, "max_lines": M} -- read a text
  file. Long files are truncated at 8000 chars; when the result has
  "truncated": true, call again with "start_line": <next_start_line>
  to continue from where you left off ("offset" works as an alias).""",
    "read_image": """read_image {"path": ..., "slot": N, "comment": "..."} -- view an
  image file under /workspace (jpg, png, webp). Images live in a
  10-slot pool you manage: pass "slot" (1-10) to place one, or omit
  it to take the first free slot, and a "comment" saying what it is
  (e.g. "band 3, lines 5-6"). If a named slot is occupied and another
  is free, the image is placed in the free slot instead and the
  result says so ("relocated"). Only pooled images are visible, so keep
  related views together (a wide band and its zoom in neighbouring
  slots). To view several related images at once use
  {"paths": [{"path": ..., "slot": N, "comment": "..."}, ...]} -- each
  entry is placed independently and the result reports every slot, so
  batch the overview sweep or L/R halves of one band; read single
  images when you need to react to one before choosing the next.
  Reading an 11th image fails -- evict first. Results report the pool.""",
    "evict_image": """evict_image {"slots": [1, 4, 7]} or {"all": true} -- remove pooled
  images. Evict in ONE batch call, not one by one: each eviction
  changes the prompt prefix and costs a full re-evaluation of the
  context. Re-read with read_image to look at an evicted image again.""",
    "read_trace": """read_trace {"job_id": ..., "format": "text"|"json"} -- read another
  agent job's trace from the database (its persisted conversation:
  every action, tool result and status report, plus the raw-reply
  reasoning trace per turn). Use spans to fetch only what you need
  instead of paging through a dump: {"start_turn": N, "end_turn": M}
  slices the reasoning trace, {"start_message": N, "end_message": M}
  slices the conversation (both 1-based, inclusive). The full trace
  is also written to traces/<job_id>.<ext> in your workspace; the
  inline result is truncated. Use it to review what a previous agent
  did and where it got confused.""",
    "crop": """crop {"band": N} -- 1:1 crop of whole band N (0-based, from
  meta.json) into work/<stem>/crops; {"line": K} for one detected
  text line K (per-line geometry in meta.json); or
  {"specs": [...]} to batch several in one deskew pass (specs may use
  {"name", "band": N} or {"name", "line": K}). Optional "pad"
  (default 40) and "out_dir". Use it instead of shelling out to
  crop.py -- the coordinates still come only from meta.json.""",
    "validate": """validate {"path": ..., "strict": false} -- structural check of a
  transcription JSON (counts, confidence percentages, errors). The
  file must have been read back with read_file after your last
  write before validate will run. Pass "promotions" to cross-check a
  promotion log against the crop manifest and your read history.""",
    "find_uncertain": """find_uncertain {"path": ...} -- list the uncertain words in a
  transcription JSON with their recipe/section/line/word_index,
  text and candidates, plus status counts. Use it instead of paging
  through the whole file to find what needs resolving.""",
    "make_view": """make_view {"path": ..., "kind": "binarize"|"invert"|"contrast"} --
  a secondary double-check view of an image (writes
  <name>.<kind>.jpg). Double-checks only; the grayscale crop is the
  primary evidence.""",
    "exec": """exec {"command": ..., "timeout_s": 60} -- run a shell command inside
  the sandbox. Keep commands short and bounded.""",
    "report_status": """report_status {"message": ..., "progress_pct": 0-100} -- report
  progress; use it often.""",
    "send_message": """send_message {"message": ..., "to": "operator"} -- message the operator.""",
    "spawn_cpu_job": """spawn_cpu_job {"spec": {...CPUJobSpec...}} -- run a job on a real
  machine. Use shape "cpu3c-2" (cheapest) and image "python:3.12-slim",
  e.g. {"shape": "cpu3c-2", "image": "python:3.12-slim",
  "command": "python3 raytracer.py --width 6400 --height 900 ...",
  "upload": ".", "downloads": [{"remote": "band0.ppm", "local": "band0.ppm"}],
  "disk_gb": 10, "lifetime": "terminate_when_done"}. The spec is
  validated before the job is created; poll with job_status. Submit all
  independent parts first, then wait. Relative upload/download paths are
  relative to your workspace: the runtime uploads your workspace and
  downloads results back into it. Have your workload print
  "PROGRESS <pct>" lines (integer 0-100) to stdout as it advances: the
  executor parses them, updates the job's progress, and notifies
  subscribers. Best-effort -- a job without them stays at 0% until it
  finishes.""",
    "spawn_ml_job": """spawn_ml_job {"spec": {...MLJobSpec...}, "name": "..."} -- delegate a
  sub-task to another agent. The spec needs at least {"prompt": ...,
  "model": ...} (the serving preset, e.g. "glimmer-1.5-720kctx"); set
  "max_turns" to bound the child. The child gets its OWN isolated
  workspace and this same tool set, so put everything it needs -- the
  goal, the context so far, the exact output file to write -- in its
  prompt; it cannot see your files. For a long prompt, write it to a
  file first with write_file and pass
  {"spec": {...without "prompt"...}, "prompt_file": "child_prompt.txt"}
  instead: the runtime reads the file, so big prompts never need
  escaping inside JSON. When the child finishes successfully,
  its workspace files are copied into your "children/<job_id>/" and you
  can read them with read_file. Poll with job_status. Nesting is capped
  (two ML generations below you at most).""",
    "job_status": """job_status {"job_id": ..., "wait_s": 30} -- status/progress of a job you spawned.
  Pass "wait_s" (up to 60) to block inside the tool and get the
  status after the wait -- one turn instead of thirty polls. Prefer
  wait_s over polling every turn.""",
}

TOOL_NAMES = tuple(_TOOL_DOCS)


def build_system_prompt(allowed_tools: Iterable[str] | None = None,
                        max_trajectory_attachments: int | None = None,
                        variant: str = "a") -> str:
    """System prompt listing only ``allowed_tools`` (all when empty/None; aliases
    resolve). Slot numbers follow ``max_trajectory_attachments`` (the pool size).
    Variant "a" is the text above; others live in ``system_prompts/``."""
    wanted = canonical_tools(allowed_tools or TOOL_NAMES)
    names = [name for name in TOOL_NAMES if name in wanted]
    if variant != "a":
        return system_prompts.render(variant, names, max_trajectory_attachments or IMAGE_POOL_SIZE)
    docs = [f"- {_TOOL_DOCS[name]}" for name in names]
    if max_trajectory_attachments and max_trajectory_attachments != IMAGE_POOL_SIZE:
        docs = [doc.replace("10-slot", f"{max_trajectory_attachments}-slot")
                    .replace("(1-10)", f"(1-{max_trajectory_attachments})")
                    .replace("an 11th image", f"a {max_trajectory_attachments + 1}th image")
                for doc in docs]
    return _SYSTEM_HEAD + "\n" + "\n".join(docs) + "\n\n" + _SYSTEM_TAIL


DEFAULT_SYSTEM_PROMPT = build_system_prompt()


# ------------------------------------------------------------------- runtime --

@dataclass
class StageContext:
    """Host-side inputs a ``prepare`` hook stages for one job's run.

    Structured tools (``crop``, ``validate``, ``make_view``) run the
    canonical toolkit scripts host-side -- never through the agent's
    shell -- so they need host paths, not guest binds. ``ro_binds``
    are still passed to the sandbox factory for any job that wants
    read-only mounts.
    """

    ro_binds: list[tuple[Path | str, str]] = field(default_factory=list)
    toolkit: Path | None = None   # host dir with crop.py / validate.py / ...
    scan: Path | None = None      # host path to the original scan (crop)
    stem: str | None = None       # page stem, for default crop out-dir


class AgentRuntime:
    """Runs one ML job: model turns <-> sandbox tools <-> orchestrator."""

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
        self._stages: dict[str, StageContext] = {}  # live runs, by job id

    # -- main loop -----------------------------------------------------------

    def run(self, job_id: str) -> Job:
        try:
            return self._run(job_id)
        finally:
            self._stages.pop(job_id, None)

    def _run(self, job_id: str) -> Job:
        job = self.store.get_job(job_id)
        if job.kind is not JobKind.ML:
            raise ValueError(f"job {job_id} is a {job.kind.value} job; only ML jobs run here")
        job = self._ensure_running(job)
        spec = job.spec
        ctx = self.store.get_ml_context(job_id)
        if not ctx.messages:
            if spec.system_prompt:
                self.store.append_message(job_id, ChatMessage("system", spec.system_prompt))
            else:  # list only the tools this job may use: others waste turns
                self.store.append_message(job_id, ChatMessage(
                    "system", build_system_prompt(
                        spec.allowed_tools or None,
                        max_trajectory_attachments=spec.max_trajectory_attachments,
                        variant=spec.prompt_variant)))
            self.store.append_message(job_id, ChatMessage("user", spec.prompt))
            ctx = self.store.get_ml_context(job_id)

        workspace = self.agents_root / job_id / "workspace"
        stage = StageContext()
        if self._prepare is not None:
            try:
                prepared = self._prepare(job, workspace)
            except Exception as e:  # staging failure must not kill the run silently
                return self._fail(job, f"prepare failed: {e}")
            if prepared is not None:
                stage = prepared
        self._stages[job_id] = stage
        sandbox = self._sandbox_factory(workspace, ro_binds=stage.ro_binds)
        turn = 0
        parse_failures = 0
        loop_failures = 0
        last_action_key: str | None = None
        action_streak = 0
        while True:
            # Re-read the spec each turn so an operator can adjust it
            # (e.g. raise max_turns) on a job that is already running.
            job = self.store.get_job(job_id)
            spec = job.spec
            if spec.max_turns is not None and turn >= spec.max_turns:
                return self._fail(job, f"max_turns ({spec.max_turns}) exceeded")
            try:
                reply_obj = self.backend.complete(
                    self._wire_messages(job_id, ctx.messages), model=spec.model,
                    job_id=job_id)
            except Exception as e:  # backend down, script exhausted, ...
                return self._fail(job, f"chat backend error: {e}")
            turn += 1
            reply = reply_obj.content
            loop = find_loop(reply)
            if loop is not None:
                # Discard before parsing: a looping reply is a symptom,
                # not an action. The raw reply stays in the trace only.
                loop_failures += 1
                self._record_trace(job_id, turn, reply_obj, action=None)
                if loop_failures >= MAX_CONSECUTIVE_LOOPS:
                    return self._fail(
                        job, f"{loop_failures} consecutive looping replies "
                             f"(last: {loop['unit']!r} x{loop['count']}); "
                             "see ctx.state['trace'] for the raw replies")
                if loop.get("fuzzy"):
                    marker = (f"[reply discarded: near-duplicate lines -- "
                              f"the same line repeated {loop['count']} times "
                              f"(counters aside)]")
                    nudge = (f"loop: your last reply repeated the same line "
                             f"{loop['count']} times in a row (only the "
                             f"counter changed). Stop enumerating and take a "
                             "different action now: change the tool, the "
                             "arguments, or the approach -- or, if the work "
                             "is genuinely stuck, use gave_up / a final "
                             "summary instead of spinning. Do not re-send a "
                             "reply that re-lists the same line.")
                else:
                    marker = (f"[reply discarded: loop detected -- "
                              f"{loop['unit']!r} repeated "
                              f"{loop['count']} times]")
                    nudge = (f"loop: your last reply repeated {loop['unit']!r} "
                             f"{loop['count']} times in a row. Stop repeating "
                             "and take a different action now: change the "
                             "tool, the arguments, or the approach -- or, if "
                             "the work is genuinely stuck, use gave_up / a "
                             "final summary instead of spinning. Do not "
                             "re-send a reply that contains the repeated "
                             "phrase.")
                self.store.append_message(job_id, ChatMessage(
                    "assistant", marker))
                self.store.append_message(job_id, ChatMessage(
                    "tool", nudge, name="loop"))
                ctx = self.store.get_ml_context(job_id)
                continue
            try:
                action = _extract_json(reply)
            except ValueError:
                # Store a marker, not the raw reply: raw generations carry
                # chat-template control tokens and prompt echoes that the
                # model then imitates in later turns. The raw reply (and
                # any separately reported reasoning) is recorded in the
                # persisted trace (ctx.state["trace"]) so the run can be
                # inspected after the fact without polluting history.
                parse_failures += 1
                self._record_trace(job_id, turn, reply_obj, action=None)
                if parse_failures >= MAX_CONSECUTIVE_PARSE_FAILURES:
                    return self._fail(
                        job, f"{parse_failures} consecutive unparseable replies; "
                             "see ctx.state['trace'] for the raw replies")
                self.store.append_message(job_id, ChatMessage(
                    "assistant", "[reply discarded: not a single JSON action]"))
                self.store.append_message(job_id, ChatMessage(
                    "tool", f"error: {_parse_error_hint(reply)}", name="parse"))
                ctx = self.store.get_ml_context(job_id)
                continue
            parse_failures = 0
            loop_failures = 0
            self._record_trace(job_id, turn, reply_obj, action=action)
            # Store the canonical action, not the raw reply (see above).
            # ensure_ascii=False keeps Polish diacritics readable in the
            # stored history and on the job page.
            self.store.append_message(job_id, ChatMessage(
                "assistant", json.dumps(action, default=str, ensure_ascii=False)))
            if isinstance(action, dict) and "final" in action:
                self._finish(job, str(action["final"]))
                return self.store.get_job(job_id)
            if isinstance(action, dict) and "tool" in action:
                # Identical-call loop: the same tool+args three times in
                # a row means the agent is not reading the results. Refuse
                # the third with a nudge instead of executing it again.
                action_key = json.dumps(action, sort_keys=True, default=str)
                action_streak = action_streak + 1 if action_key == last_action_key else 1
                last_action_key = action_key
                if is_open_poll(self.store, job, action):
                    action_streak = 0  # the answer can change: waiting is no loop
                if action_streak >= MAX_IDENTICAL_CALL_STREAK:
                    action_streak = 0
                    result = {"error": (
                        f"you made this exact call {MAX_IDENTICAL_CALL_STREAK} "
                        "times in a row. The result above already told you "
                        "what happened -- change the tool, the arguments, "
                        "or the approach, or finish. Do not re-send this "
                        "call unchanged.")}
                else:
                    result = self._dispatch(job, sandbox, str(action.get("tool", "")),
                                            action.get("args") if isinstance(action.get("args"), dict) else {})
                self.store.append_message(job_id, ChatMessage(
                    "tool", truncate(json.dumps(result, default=str, ensure_ascii=False)),
                    name=str(action.get("tool", ""))))
            else:
                self.store.append_message(job_id, ChatMessage(
                    "tool", 'error: expected {"tool": ..., "args": {...}} or {"final": ...}',
                    name="parse"))
            ctx = self.store.get_ml_context(job_id)

    # -- helpers -------------------------------------------------------------

    def _record_trace(self, job_id: str, turn: int, reply_obj: BackendReply,
                      *, action: Any) -> None:
        """Persist one turn's raw reply + reasoning in ctx.state["trace"].

        The conversation history keeps only canonical actions (see the
        loop), but inspection needs what the model actually emitted --
        including reasoning and prompt echoes. The trace is a ring of
        the last 50 turns, each capped so a pathological reply cannot
        bloat the database without bound.
        """
        cap = 16000
        entry = {
            "turn": turn,
            "reasoning": (reply_obj.reasoning or "")[:cap],
            "reply": reply_obj.content[:cap],
            "action": action,
            "prompt_tokens": reply_obj.prompt_tokens,
            "completion_tokens": reply_obj.completion_tokens,
        }
        if len(reply_obj.content) > cap:
            entry["reply_truncated"] = True
        ctx = self.store.get_ml_context(job_id)
        trace = list(ctx.state.get("trace", []))
        trace.append(entry)
        ctx.state["trace"] = trace[-50:]
        run_totals.add(ctx.state, reply_obj.prompt_tokens, reply_obj.completion_tokens)
        if reply_obj.prompt_tokens is not None:
            # Latest real context size, for the dashboard's Agents table.
            ctx.state["context_tokens"] = reply_obj.prompt_tokens
        self.store.set_ml_context(job_id, ctx)

    def _wire_messages(self, job_id: str, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Resolve stored image path references to data URIs for sending.

        The store keeps ``{"path": ..., "media_type": ...}`` (relative to
        the job's workspace); the backend wants a ``data:`` URL. Messages
        without path references pass through unchanged.

        Only images still in the agent's pool (capped by the job's
        ``max_trajectory_attachments``, default ``IMAGE_POOL_SIZE``)
        are sent as data URIs; evicted ones keep only their stored
        ``[image: path]`` marker. Without the pool every band/crop
        read stayed in the prompt forever -- a 35-image run reached a
        ~16MB request body, which the server rejects (413). The agent
        re-reads with ``read_image`` if it needs to look at an older
        image again.
        """
        workspace = self.agents_root / job_id / "workspace"
        # Only images still in the agent's pool go out as data URIs.
        # Evicted attachments keep their "[image: path]" marker text
        # but lose the pixels -- the agent re-reads with read_image if
        # it needs to look at one again. Without the pool, every band
        # and crop read stayed in the prompt forever (133k tokens and
        # a ~16MB request body on one real page).
        pool = self._pool(self.store.get_job(job_id))
        pooled = {entry["path"] for entry in pool if isinstance(entry, dict) and entry}
        out: list[ChatMessage] = []
        for message in messages:
            if not message.images:
                out.append(message)
                continue
            images: list[dict] = []
            for image in message.images:
                if "path" in image and image["path"] not in pooled:
                    continue  # evicted from the pool: marker text only
                if "path" in image:
                    # Resolve again: the agent may have replaced the file with a symlink.
                    try:
                        data = resolve_inside(workspace, image["path"]).read_bytes()
                    except (OSError, ValueError):
                        message = replace(message, content=message.content + " [image unavailable]")
                        continue
                    images.append({"url": "data:"
                                         f"{image['media_type']};base64,"
                                         + base64.b64encode(data).decode(),
                                   "media_type": image["media_type"]})
                else:
                    images.append(dict(image))
            out.append(replace(message, images=tuple(images)))
        return out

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
        ctx = self.store.get_ml_context(job.id)
        ctx.summary = f"FAILED: {error}"
        self.store.set_ml_context(job.id, ctx)
        if not job.is_terminal:
            self._transition(job.id, JobStatus.FAILED, error=error)
        return self.store.get_job(job.id)

    def _finish(self, job: Job, summary: str) -> None:
        ctx = self.store.get_ml_context(job.id)
        ctx.summary = summary
        self.store.set_ml_context(job.id, ctx)
        collect_child_outputs(self.store, self.agents_root, job)
        if not job.is_terminal:
            self._transition(job.id, JobStatus.SUCCEEDED)

    def _allowed(self, job: Job, tool: str) -> bool:
        """``tool`` is a canonical name; ``allowed_tools`` may use aliases."""
        return tool in (canonical_tools(job.spec.allowed_tools) or TOOL_NAMES)

    # -- tools ---------------------------------------------------------------

    def _dispatch(self, job: Job, sandbox: Sandbox, tool: str, args: dict) -> dict:
        tool = TOOL_ALIASES.get(tool, tool)
        if not self._allowed(job, tool):
            allowed = canonical_tools(job.spec.allowed_tools) or TOOL_NAMES
            return {"error": f"tool {tool!r} is not allowed for this job. "
                             f"Your allowed tools are: {', '.join(allowed)}. "
                             "Do not retry with a different spelling of this "
                             "tool -- use one of the allowed tools instead."}
        handler = getattr(self, f"_tool_{tool}", None)
        if handler is None:
            return {"error": f"unknown tool {tool!r}; available: {', '.join(TOOL_NAMES)}"}
        try:
            return handler(job, sandbox, args)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def _tool_write_file(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        return write_file(self.store, job, sandbox.workspace, args)

    def _tool_read_file(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        return read_file(self.store, job, sandbox.workspace, args)

    _IMAGE_MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                          ".png": "image/png", ".webp": "image/webp"}

    # -- image pool ----------------------------------------------------------
    # The agent manages a fixed pool of slots (IMAGE_POOL_SIZE by
    # default, or the job's max_trajectory_attachments). Only pooled
    # images are sent as data URIs (see _wire_messages) -- that cap on
    # wire attachments, not any token budget, is what keeps a request
    # from blowing the server's body-size limit. The pool lives in
    # ctx.state["image_pool"] as a list of slot entries (None or
    # {"path", "media_type", "comment"}).
    def _pool_size(self, job: Job) -> int:
        size = getattr(job.spec, "max_trajectory_attachments", None)
        return size if isinstance(size, int) and size > 0 else IMAGE_POOL_SIZE

    def _pool(self, job: Job) -> list:
        size = self._pool_size(job)
        pool = self.store.get_ml_context(job.id).state.get("image_pool")
        if not isinstance(pool, list) or len(pool) != size:
            return [None] * size
        return list(pool)

    def _save_pool(self, job_id: str, pool: list) -> None:
        ctx = self.store.get_ml_context(job_id)
        ctx.state["image_pool"] = pool
        self.store.set_ml_context(job_id, ctx)

    @staticmethod
    def _pool_summary(pool: list) -> list[dict]:
        return [{"slot": i + 1, "path": e["path"], "comment": e.get("comment") or ""}
                for i, e in enumerate(pool) if isinstance(e, dict) and e]

    def _place_image(self, job: Job, sandbox: Sandbox, pool: list,
                     path: str, slot: Any, comment: str) -> tuple[dict, bool]:
        """Place one image in ``pool`` (mutated in place).

        Returns ``(result, placed)``; ``placed`` is True only when a new
        pool entry was written (the caller then attaches the image as a
        user message). An occupied named slot relocates to the first free
        slot instead of failing; only a truly full pool errors.
        """
        try:
            target, rel = resolve_guest(sandbox.workspace, path)
        except ValueError as e:
            return {"error": str(e), "path": path}, False
        media_type = self._IMAGE_MEDIA_TYPES.get(target.suffix.lower())
        if media_type is None:
            return {"error": f"not a viewable image: {path!r} "
                             f"(supported: {', '.join(sorted(self._IMAGE_MEDIA_TYPES))})",
                    "path": rel}, False
        if not target.is_file():
            return {"error": f"no such file: {path}", "path": rel}, False
        size = self._pool_size(job)
        free = [i for i, e in enumerate(pool) if not (isinstance(e, dict) and e)]
        relocated_from: int | None = None
        relocated_over: str | None = None
        if slot is not None:
            try:
                slot = int(slot)
            except (TypeError, ValueError):
                return {"error": f"slot must be an integer 1..{size}",
                        "path": rel}, False
            if not 1 <= slot <= size:
                return {"error": f"slot must be 1..{size}, got {slot}",
                        "path": rel}, False
            existing = pool[slot - 1]
            if isinstance(existing, dict) and existing and existing.get("path") == rel:
                return {"ok": True, "path": rel, "slot": slot,
                        "note": "already in the pool; no change"}, False
            if isinstance(existing, dict) and existing:
                if not free:
                    return {"error": f"slot {slot} already holds {existing['path']} "
                                     f"and the image pool is full ({size}/{size}) -- "
                                     "evict some slots with evict_image first, "
                                     "several at once, not one by one (each "
                                     "single eviction breaks the cached prompt "
                                     "prefix and costs a full re-evaluation). "
                                     f"Current pool: {self._pool_summary(pool)}",
                            "path": rel}, False
                relocated_from, relocated_over = slot, existing["path"]
                slot = free[0] + 1
        else:
            if not free:
                return {"error": f"image pool is full ({size}/{size}) -- "
                                 f"trajectory attachment cap. Evict some slots "
                                 "with evict_image first -- evict several at "
                                 "once, not one by one (each single eviction "
                                 "breaks the cached prompt prefix and costs a "
                                 "full re-evaluation). "
                                 f"Current pool: {self._pool_summary(pool)}",
                        "path": rel}, False
            slot = free[0] + 1
        pool[slot - 1] = {"path": rel, "media_type": media_type,
                          "comment": str(comment or "")}
        result: dict[str, Any] = {"ok": True, "path": rel, "slot": slot,
                "bytes": target.stat().st_size, "media_type": media_type,
                "note": f"image in pool slot {slot}; visible from your next turn"}
        if relocated_from is not None:
            result["relocated"] = {"requested_slot": relocated_from,
                                   "occupied_by": relocated_over}
            result["note"] = (f"requested slot {relocated_from} already held "
                              f"{relocated_over}, so this image went into free "
                              f"slot {slot} instead; visible from your next turn")
        return result, True

    def _tool_read_image(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        """Read one image, or a batch via ``paths``.

        Batch entries are path strings or ``{"path", "slot", "comment"}``
        dicts; each is placed independently (a missing file or full pool
        fails only that entry), then every placed image is attached as
        its own user message in order. The batch result reports each
        placement so the agent can tell the images apart by slot.
        """
        if isinstance(args.get("paths"), list):
            items: list[dict] = []
            for entry in args["paths"]:
                if isinstance(entry, str):
                    items.append({"path": entry})
                elif isinstance(entry, dict) and "path" in entry:
                    items.append(entry)
                else:
                    items.append({"_invalid": entry})
            batch = True
        elif "path" in args:
            items = [args]
            batch = False
        else:
            return {"error": "read_image needs 'path' or a list of 'paths'"}

        pool = self._pool(job)
        results: list[dict] = []
        placed: list[tuple[str, str, int]] = []  # (path, media_type, slot)
        for item in items:
            if "_invalid" in item:
                results.append({"error": f"invalid read_image entry: {item['_invalid']!r} "
                                         "(expected a path string or a dict with 'path')"})
                continue
            result, was_placed = self._place_image(
                job, sandbox, pool, str(item["path"]),
                item.get("slot"), str(item.get("comment") or ""))
            results.append(result)
            if was_placed:
                placed.append((result["path"], result["media_type"], result["slot"]))
        if placed:
            self._save_pool(job.id, pool)
            # Re-read warning: reading the same path again with no crop in
            # between is a duplicate view (measured: same band twice, same
            # 9-band batch twice). Crop work resets the counter.
            ctx = self.store.get_ml_context(job.id)
            reads = dict(ctx.state.get("image_reads", {}))
            crop_count = int(ctx.state.get("crop_count", 0))
            for rel, _media, _slot in placed:
                if reads.get(rel) == crop_count:
                    for result in results:
                        if result.get("path") == rel and result.get("ok"):
                            result["warning"] = (
                                f"re-reading {rel} with no crop in between -- "
                                "this is a duplicate view. If you need it "
                                "again, crop a different region or use "
                                "make_view; do not re-read the same file to "
                                "re-see the same pixels.")
                reads[rel] = crop_count
            ctx.state["image_reads"] = reads
            self.store.set_ml_context(job.id, ctx)
            # Attach each image as its own user message so it lands in the
            # next turn's context; the inline result only confirms them.
            for rel, media_type, slot in placed:
                self.store.append_message(job.id, ChatMessage(
                    "user", f"[image: {rel}] (pool slot {slot})",
                    images=({"path": rel, "media_type": media_type, "slot": slot},)))
        if not batch:
            result = results[0]
            if "error" not in result:
                result["pool"] = self._pool_summary(pool)
            return result
        return {"ok": all(r.get("ok") for r in results),
                "images": results,
                "placed": len(placed),
                "note": (f"{len(placed)} of {len(results)} image(s) placed; "
                         "visible from your next turn") if placed
                        else "no images placed",
                "pool": self._pool_summary(pool)}

    def _tool_evict_image(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        """Evict pooled images. Batch evictions in ONE call.

        Each eviction changes the prompt prefix, so evicting one image
        at a time makes the server re-evaluate the prompt on every
        turn. Evict several slots together (or {"all": true}) so the
        prefix breaks only once.
        """
        size = self._pool_size(job)
        pool = self._pool(job)
        if args.get("all"):
            wanted = list(range(1, size + 1))
        elif args.get("slots") is not None:
            try:
                wanted = [int(s) for s in args["slots"]]
            except (TypeError, ValueError):
                return {"error": f"slots must be a list of integers 1..{size}"}
        elif args.get("slot") is not None:
            try:
                wanted = [int(args["slot"])]
            except (TypeError, ValueError):
                return {"error": f"slot must be an integer 1..{size}"}
        else:
            return {"error": "evict_image needs 'slots' (list), 'slot' (int), or 'all': true"}
        evicted, free = [], []
        for slot in wanted:
            if not 1 <= slot <= size:
                return {"error": f"slot must be 1..{size}, got {slot}"}
            entry = pool[slot - 1]
            if isinstance(entry, dict) and entry:
                evicted.append({"slot": slot, "path": entry["path"]})
                pool[slot - 1] = None
            else:
                free.append(slot)
        if evicted:
            self._save_pool(job.id, pool)
        return {"ok": True, "evicted": evicted,
                "already_free": free,
                "pool": self._pool_summary(pool),
                "note": "evicted images keep their [image: ...] marker in history "
                        "but are no longer sent as pixels; re-read with read_image "
                        "to look at one again"}

    def _tool_read_trace(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        return read_trace(self.store, job, sandbox.workspace, args)

    def _tool_exec(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        result: ExecResult = sandbox.exec(str(args["command"]),
                                          timeout_s=float(args.get("timeout_s", self.default_timeout_s)))
        return {"returncode": result.returncode, "timed_out": result.timed_out,
                "stdout": truncate(result.stdout), "stderr": truncate(result.stderr)}

    def _tool_report_status(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        message = str(args.get("message", "")).strip()
        if not message:
            return {"error": "report_status requires a non-empty 'message'"}
        progress = args.get("progress_pct")
        ctx = self.store.get_ml_context(job.id)
        reports = list(ctx.state.get("status_reports", []))
        reports.append({"at": datetime.now(timezone.utc).isoformat(),
                        "turn": len(ctx.messages), "message": message,
                        "progress_pct": progress})
        ctx.state["status_reports"] = reports[-50:]
        self.store.set_ml_context(job.id, ctx)
        self.router.emit(Event.AGENT_STATUS,
                         f"agent {job.name or job.id}: {message}",
                         job_id=job.id, kind=JobKind.ML,
                         payload={"message": message, "progress_pct": progress})
        if progress is not None:
            try:
                self._notify_progress(job.id, float(progress))
            except Exception as e:  # a bad progress value must not kill the turn
                return {"error": f"invalid progress_pct: {e}"}
        return {"ok": True, "recorded": len(reports)}

    def _tool_send_message(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        message = str(args.get("message", "")).strip()
        if not message:
            return {"error": "send_message requires a non-empty 'message'"}
        to = str(args.get("to", "operator"))
        self.router.emit(Event.AGENT_MESSAGE,
                         f"agent {job.name or job.id} -> {to}: {message}",
                         job_id=job.id, kind=JobKind.ML,
                         payload={"to": to, "message": message})
        return {"ok": True, "to": to}

    # -- structured toolkit tools (host-side, no agent shell) ----------------
    def _run_tool_script(self, job: Job, sandbox: Sandbox, script: str,
                         argv: list[str], *, timeout_s: float = 300.0) -> dict:
        """Run a toolkit script host-side with the workspace as CWD.

        The agent never runs Python itself: these tools wrap the
        canonical scripts (crop.py, validate.py, make_view.py) so the
        prompt rules (meta.json geometry, deskew cache, manifest) hold
        by construction. CWD is the workspace so ``work/<stem>/``
        lookups and the deskew cache resolve exactly as the scripts
        expect.
        """
        stage = self._stages.get(job.id)
        if stage is None or stage.toolkit is None:
            return {"error": f"{script} needs a staged toolkit (cookbook stage)"}
        script_path = stage.toolkit / script
        if not script_path.is_file():
            return {"error": f"toolkit script not found: {script_path}"}
        if link := find_escaping_link(sandbox.workspace):  # the script would follow it
            return {"error": f"{script}: remove the symlink {link!r}, it leads outside /workspace"}
        try:
            proc = subprocess.run(
                [self._tool_python, "-I", str(script_path), *argv],
                cwd=sandbox.workspace, capture_output=True, text=True,
                timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"error": f"{script} timed out after {timeout_s:.0f}s"}
        except OSError as e:
            return {"error": f"could not run {script}: {e}"}
        return {"returncode": proc.returncode,
                "stdout": truncate(proc.stdout), "stderr": truncate(proc.stderr),
                "ok": proc.returncode == 0}

    def _tool_crop(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        """1:1 detail crop from the original scan, deskewed, JPEG q95.

        Forms (exactly one): ``{"band": N}`` (whole band N, 0-based, from
        meta.json), ``{"line": K}`` (one detected text line K, geometry
        from meta.json's per-line entries -- ``{"band": N, "line": K}``
        also works, the line geometry wins), ``{"name", "x0", "y0",
        "x1", "y1"}`` (single rectangle), or ``{"specs": [...]}``
        (batched, one deskew pass; specs may use ``{"name", "band": N}``
        or ``{"name", "line": K}`` instead of coordinates). ``pad``
        (default 40) adds px on all sides; ``out_dir`` defaults to
        ``work/<stem>/crops``. The script reports which meta.json bands
        each crop overlaps in its manifest entries.
        """
        stage = self._stages.get(job.id)
        if stage is None or stage.scan is None:
            return {"error": "crop needs a staged scan (cookbook stage)"}
        specs = args.get("specs") if isinstance(args.get("specs"), list) else []
        for item in (args, *specs):  # the script writes <out_dir>/<name>.jpg
            name = item.get("name") if isinstance(item, dict) else None
            if name and not is_plain_name(str(name)):
                return {"error": f"name must be a plain file name, got {name!r}"}
        argv = [str(stage.scan)]
        try:
            pad = int(args.get("pad", 40))
        except (TypeError, ValueError):
            return {"error": "pad must be an integer"}
        argv += ["--pad", str(pad)]
        out_dir = args.get("out_dir") or f"work/{stage.stem or ''}/crops"
        out_host, out_dir = resolve_guest(sandbox.workspace, out_dir)
        argv += ["--out-dir", str(out_host)]
        if "line" in args:
            try:
                line = int(args["line"])
            except (TypeError, ValueError):
                return {"error": "line must be an integer"}
            argv += ["--line", str(line)]
            argv += ["--name", str(args.get("name") or f"line_{line:02d}_full")]
        elif "band" in args:
            try:
                argv += ["--band", str(int(args["band"]))]
            except (TypeError, ValueError):
                return {"error": "band must be an integer"}
            argv += ["--name", str(args.get("name") or f"band_{int(args['band']):02d}_full")]
        elif "specs" in args:
            specs = args["specs"]
            if not isinstance(specs, list) or not specs:
                return {"error": "specs must be a non-empty list"}
            for spec in specs:
                if not isinstance(spec, dict) or "name" not in spec:
                    return {"error": f"bad spec (needs 'name'): {spec!r}"}
                try:
                    if "band" in spec:
                        argv += ["--band-spec", f"{spec['name']}:{int(spec['band'])}"]
                    elif "line" in spec:
                        argv += ["--line-spec", f"{spec['name']}:{int(spec['line'])}"]
                    else:
                        argv += ["--spec",
                                 f"{spec['name']}:{int(spec['x0'])}:{int(spec['y0'])}:"
                                 f"{int(spec['x1'])}:{int(spec['y1'])}"]
                except (KeyError, TypeError, ValueError):
                    return {"error": f"bad spec (needs name + band/line or "
                                     f"x0/y0/x1/y1): {spec!r}"}
        elif all(k in args for k in ("x0", "y0", "x1", "y1")):
            try:
                # Right behind the scan: argparse in Python 3.11 rejects positionals split by options.
                argv[1:1] = [str(int(args[k])) for k in ("x0", "y0", "x1", "y1")]
            except (TypeError, ValueError):
                return {"error": "x0/y0/x1/y1 must be integers"}
            argv += ["--name", str(args.get("name") or f"crop_{args['x0']}_{args['y0']}_{args['x1']}_{args['y1']}")]
        else:
            return {"error": "crop needs 'line', 'band', 'specs', or x0/y0/x1/y1"}
        result = self._run_tool_script(job, sandbox, "crop.py", argv)
        if result.get("ok"):
            result["out_dir"] = out_dir
            # A crop resets the read_image duplicate-view warning.
            ctx = self.store.get_ml_context(job.id)
            ctx.state["crop_count"] = int(ctx.state.get("crop_count", 0)) + 1
            self.store.set_ml_context(job.id, ctx)
        return result

    def _tool_validate(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        """Structural check of a transcription JSON (toolkit/validate.py).

        Returns the validator's stdout (word counts, confidence
        percentages, structural errors) and ``ok``. ``strict`` also
        gates on the hard bar (>=90% certain, <=5% uncertain, <=5%
        gave_up); the ~95% figure is an aim, never a gate.

        Read-back gate: the file must have been read with ``read_file``
        after the last ``write_file`` to it -- agents skipped this
        self-check repeatedly, hand-counting stats instead. With
        ``promotions`` given, validate.py checks the promotion log's
        indices/fields, and the runtime cross-checks each cited crop
        against the crop manifest and the agent's own read history
        (see ``agent_review.py`` for what that means for a validator).
        """
        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            return {"error": "validate requires args.path"}
        target, path = resolve_guest(sandbox.workspace, path)
        if not target.is_file():
            return {"error": f"no such file: {path}"}
        ctx = self.store.get_ml_context(job.id)
        if path not in list(ctx.state.get("verified_reads", [])):
            return {"error": f"read-back gate: read {path} with read_file "
                             "after your last write before validating it "
                             "-- re-read the file you wrote and check it, "
                             "then call validate again"}
        argv = [str(target)]
        if args.get("strict"):
            argv.append("--strict")
        promotions = args.get("promotions")
        if promotions:
            prom_host, promotions = resolve_guest(sandbox.workspace, promotions)
            if not prom_host.is_file():
                return {"error": f"no such promotions file: {promotions}"}
            argv += ["--promotions", str(prom_host)]
        result = self._run_tool_script(job, sandbox, "validate.py", argv)
        if promotions and result.get("ok") is not None:
            crosscheck = crosscheck_promotions(
                sandbox.workspace, target, prom_host, ctx.state.get("image_reads", {}))
            result["promotion_crosscheck"] = crosscheck
            if crosscheck["problems"]:
                result["ok"] = False
                result["promotion_problems"] = crosscheck["problems"]
        return result

    def _tool_find_uncertain(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        return find_uncertain(sandbox.workspace, args)

    def _tool_make_view(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        """Secondary double-check view of an image (toolkit/make_view.py).

        ``kind`` is ``binarize`` (threshold), ``invert``, or
        ``contrast`` (percentile stretch). Writes a new JPEG next to
        the source (``<name>.<kind>.jpg``) unless ``out`` is given.
        Double-checks only: the grayscale crop is always the primary
        evidence.
        """
        path = args.get("path")
        kind = str(args.get("kind", "")).lower()
        if not isinstance(path, str) or not path.strip():
            return {"error": "make_view requires args.path"}
        if kind not in ("binarize", "invert", "contrast"):
            return {"error": f"kind must be binarize|invert|contrast, got {kind!r}"}
        target, path = resolve_guest(sandbox.workspace, path)
        if not target.is_file():
            return {"error": f"no such file: {path}"}
        if args.get("out"):
            out = args["out"]
        else:  # next to the source: work/.../band00.jpg -> band00.binarize.jpg
            out = str(target.with_name(f"{target.stem}.{kind}.jpg")
                      .relative_to(sandbox.workspace.resolve()))
        out_host, out = resolve_guest(sandbox.workspace, out)
        result = self._run_tool_script(
            job, sandbox, "make_view.py",
            [str(target), "--kind", kind, "--out", str(out_host)])
        if result.get("ok"):
            result["out"] = out
        return result

    def _tool_spawn_cpu_job(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        return spawn_cpu_job(self.store, sandbox.workspace, job, args)

    def _tool_spawn_ml_job(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        return spawn_ml_job(self.store, sandbox.workspace, job, args, TOOL_NAMES)

    def _tool_job_status(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        return job_status(self.store, job, args)

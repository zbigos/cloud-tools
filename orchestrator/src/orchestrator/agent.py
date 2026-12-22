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
import http.client
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
from dataclasses import replace
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .cpu import CPUJobSpec
from .ml import MLJobSpec, ChatMessage
from .notifications import Event, Router
from .sandbox import BwrapSandbox, ExecResult, Sandbox, sandbox_available
from .schema import Job, JobKind, JobStatus
from .store import JobStore

MAX_TOOL_OUTPUT_CHARS = 8000

# Per-job image pool: the agent manages up to this many images at
# once (see _tool_read_image / _tool_evict_image). Only pooled images
# are sent as data URIs on the wire (see _wire_messages).
IMAGE_POOL_SIZE = 10

# Consecutive unparseable replies before the run fails fast. A model
# echoing its prompt or emitting the wrong JSON shape does not recover
# by being told the same hint 24 times (measured on cookbook jobs).
MAX_CONSECUTIVE_PARSE_FAILURES = 3

DEFAULT_SYSTEM_PROMPT = """You are an autonomous agent working inside a sealed local sandbox.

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

Tools (args are exact):
- write_file {"path": ..., "content": ..., "append": false} -- writes a
  file under /workspace (overwrites by default; pass "append": true to
  add to an existing file). Build large files in several append calls.
- read_file {"path": ..., "start_line": N, "max_lines": M} -- read a text
  file. Long files are truncated at 8000 chars; when the result has
  "truncated": true, call again with "start_line": <next_start_line>
  to continue from where you left off ("offset" works as an alias).
- read_image {"path": ..., "slot": N, "comment": "..."} -- view an
  image file under /workspace (jpg, png, webp). Images live in a
  10-slot pool you manage: pass "slot" (1-10) to place one, or omit
  it to take the first free slot, and a "comment" saying what it is
  (e.g. "band 3, lines 5-6"). Only pooled images are visible, so keep
  related views together (a wide band and its zoom in neighbouring
  slots). Read ONE image at a time, never several in a row. Reading
  an 11th image fails -- evict first. Results report the pool.
- evict_image {"slots": [1, 4, 7]} or {"all": true} -- remove pooled
  images. Evict in ONE batch call, not one by one: each eviction
  changes the prompt prefix and costs a full re-evaluation of the
  context. Re-read with read_image to look at an evicted image again.
- read_trace {"job_id": ..., "format": "text"|"json"} -- read another
  agent job's trace from the database (its persisted conversation:
  every action, tool result and status report, plus the raw-reply
  reasoning trace per turn). Use spans to fetch only what you need
  instead of paging through a dump: {"start_turn": N, "end_turn": M}
  slices the reasoning trace, {"start_message": N, "end_message": M}
  slices the conversation (both 1-based, inclusive). The full trace
  is also written to traces/<job_id>.<ext> in your workspace; the
  inline result is truncated. Use it to review what a previous agent
  did and where it got confused.
- crop {"band": N} -- 1:1 crop of whole band N (0-based, from
  meta.json) into work/<stem>/crops; or {"name", "x0", "y0", "x1",
  "y1"} for one rectangle; or {"specs": [...]} to batch several in
  one deskew pass. Optional "pad" (default 40) and "out_dir". Use it
  instead of shelling out to crop.py -- the coordinates still come
  only from meta.json.
- validate {"path": ..., "strict": false} -- structural check of a
  transcription JSON (counts, confidence percentages, errors).
- make_view {"path": ..., "kind": "binarize"|"invert"|"contrast"} --
  a secondary double-check view of an image (writes
  <name>.<kind>.jpg). Double-checks only; the grayscale crop is the
  primary evidence.
- exec {"command": ..., "timeout_s": 60} -- run a shell command inside
  the sandbox. Keep commands short and bounded. (Some jobs do not
  allow it -- use the structured tools above instead.)
- report_status {"message": ..., "progress_pct": 0-100} -- report
  progress; use it often.
- send_message {"message": ..., "to": "operator"} -- message the operator.
- spawn_cpu_job {"spec": {...CPUJobSpec...}} -- run a job on a real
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
  finishes.
- spawn_ml_job {"spec": {...MLJobSpec...}, "name": "..."} -- delegate a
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
  (two ML generations below you at most).
- job_status {"job_id": ..., "wait_s": 30} -- status/progress of a job you spawned.
  Pass "wait_s" (up to 60) to block inside the tool and get the
  status after the wait -- one turn instead of thirty polls. Prefer
  wait_s over polling every turn.

Environment: /workspace is writable, everything else is read-only, and
you have NO internet access. Do not try to install packages or reach
the network.

Finish only with {"final": ...} once the work is verified, not merely attempted."""

TOOL_NAMES = ("write_file", "read_file", "read_image", "evict_image",
              "read_trace", "crop", "validate", "make_view", "exec",
              "report_status", "send_message", "spawn_cpu_job",
              "spawn_ml_job", "job_status")
# MLJobSpec.allowed_tools may use the older short name for spawning.
TOOL_ALIASES = {"cpu_job": "spawn_cpu_job", "ml_job": "spawn_ml_job"}

# How many ML generations below a root job may spawn further ML jobs:
# root -> child -> grandchild is allowed; the grandchild may not spawn.
MAX_ML_SPAWN_DEPTH = 2


# ---------------------------------------------------------------- backends --

@dataclass
class BackendReply:
    """One model turn: the raw reply text plus any reasoning the server
    reported separately (``reasoning_content`` / ``reasoning`` fields).

    With ``reasoning_format: "none"`` the reasoning is inline in
    ``content`` instead, and ``reasoning`` stays ``None``. The server's
    ``usage`` block, when present, gives the *real* prompt/completion
    token counts -- the runtime records all of it in the job's
    persisted trace (see ``AgentRuntime._record_trace``) so a run can
    be inspected after the fact from the database alone.
    """

    content: str
    reasoning: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def _usage_int(usage: dict, *keys: str) -> int | None:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


class ChatBackend(Protocol):
    def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                 job_id: str | None = None) -> BackendReply:
        """Return the model's raw reply for the given conversation."""
        ...


def _wire_message(message: ChatMessage) -> dict[str, Any]:
    """One message as sent over HTTP.

    Plain messages keep the simple ``content`` string. Messages with
    images send OpenAI-style content parts (text first, then one
    ``image_url`` part per image). Images must already be in wire form
    (``{"url": "data:...", "media_type": ...}``); the runtime resolves
    stored path references before calling the backend.
    """
    wire: dict[str, Any] = {"role": message.role}
    if message.name:
        wire["name"] = message.name
    if message.tool_call_id:
        wire["tool_call_id"] = message.tool_call_id
    if not message.images:
        wire["content"] = message.content
        return wire
    parts: list[dict[str, Any]] = []
    if message.content:
        parts.append({"type": "text", "text": message.content})
    for image in message.images:
        if "url" not in image:
            raise RuntimeError(
                f"image not resolved to a data URI before sending: {image!r}")
        parts.append({"type": "image_url",
                      "image_url": {"url": image["url"]}})
    wire["content"] = parts
    return wire


@dataclass
class HttpChatBackend:
    """OpenAI-compatible chat completions (llama-server, vLLM, ...)."""

    base_url: str            # e.g. http://127.0.0.1:8088 (podctl model tunnel)
    api_key: str | None = None
    timeout_s: float = 300.0
    temperature: float = 0.2
    max_tokens: int = 8192
    # llama-server's native reasoning parser (the default) 500s with
    # "does not match the expected peg-native format" when a reasoning
    # model's generation doesn't follow its chat-template channel
    # structure -- reliably so on long tasks. Asking for raw text and
    # extracting the JSON ourselves (see _extract_json) sidesteps it.
    reasoning_format: str | None = "none"

    def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                 job_id: str | None = None) -> str:
        payload: dict[str, Any] = {
            "model": model or "glimmer-1.5",
            # Tool results must carry their name: llama.cpp's chat template
            # rejects a tool message with neither a name nor a tool_call_id.
            "messages": [_wire_message(m) for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
            **({"reasoning_format": self.reasoning_format}
               if self.reasoning_format is not None else {}),
        }
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
                     **({"X-Orchestrator-Job-Id": job_id} if job_id else {})},
            method="POST")
        last_error: Exception | None = None
        for attempt, delay in enumerate((0.0, 2.0, 6.0)):
            if delay:
                time.sleep(delay)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode())
                break
            except urllib.error.HTTPError as e:
                if e.code >= 500 and attempt < 2:
                    last_error = e
                    e.close()
                    continue
                detail = e.read().decode(errors="replace")[:500]
                raise RuntimeError(f"chat backend HTTP {e.code}: {detail}") from e
            except (urllib.error.URLError, http.client.HTTPException,
                    ConnectionResetError) as e:
                # URLError: unreachable; HTTPException covers a dropped
                # connection mid-response ("Remote end closed connection
                # without response") -- the tunnel/GPU does this under
                # parallel load. Retrying is cheap; failing the job is not.
                if attempt < 2:
                    last_error = e
                    continue
                raise RuntimeError(f"chat backend unreachable at {self.base_url}: {e}") from e
        else:  # pragma: no cover - loop always breaks or raises
            raise RuntimeError(f"chat backend failed: {last_error}")
        try:
            message = body["choices"][0]["message"]
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
            return BackendReply(
                content=str(message["content"]),
                reasoning=str(reasoning) if reasoning else None,
                prompt_tokens=_usage_int(usage, "prompt_tokens", "input_tokens"),
                completion_tokens=_usage_int(usage, "completion_tokens", "output_tokens"))
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"unexpected chat backend response: {str(body)[:300]!r}") from e


@dataclass
class ScriptedBackend:
    """Replays canned replies in order; for tests and local demos."""

    replies: list[str]
    calls: list[list[ChatMessage]] = field(default_factory=list)
    _index: int = field(default=0, repr=False)

    def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                 job_id: str | None = None) -> BackendReply:
        self.calls.append(list(messages))
        if self._index >= len(self.replies):
            raise RuntimeError("ScriptedBackend: no more canned replies")
        reply = self.replies[self._index]
        self._index += 1
        return BackendReply(content=reply)


# ------------------------------------------------------------------- runtime --

def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated, {len(text) - limit} more chars]"


def _parse_error_hint(reply: str) -> str:
    """Explain, as specifically as we can tell, why a reply had no action."""
    if "{" not in reply:
        return ("no JSON object found in your reply. Reply with exactly one "
                "JSON object and nothing else, e.g. "
                '{"tool": "report_status", "args": {"message": "..."}}.')
    if "|start|>" in reply or "assistant to=" in reply:
        return ("your reply used chat-template markers (to=self / "
                "to=commentary / <|start|> ...) and bare JSON arguments. "
                "Reply with exactly one object and no markers, e.g. "
                '{"tool": "read_file", "args": {"path": "vocabulary.md"}}.')
    return ("a JSON object was present but none parsed as an action "
            '{"tool": ...} / {"final": ...}. Common causes: literal line '
            "breaks inside string values (escape them as \\n), prose or "
            "other text around the JSON, or more than one message. Send "
            "exactly one JSON object, nothing before or after it.")


_TEMPLATE_TOOL_RE = re.compile(
    r"assistant to=([A-Za-z_][\w]*)<\s*\|message\|>\s*(\{)", re.DOTALL)
_TEMPLATE_NON_TOOLS = {"self", "commentary", "user", "system"}


def _extract_json(text: str) -> Any:
    """Pull the first *action* JSON object out of a model reply.

    With ``reasoning_format: "none"`` the reply is raw generation text:
    it may echo the prompt (including example JSON skeletons that are
    not valid JSON) and carry chat-template control tokens before the
    real action. Scan every ``{`` and return the first object that
    decodes and looks like an action -- ``{"tool": ...}`` or
    ``{"final": ...}``.

    Fallback: the model sometimes answers in chat-template style,
    emitting ``< |start|>assistant to=<tool>< |message|>{bare args}``
    (with self/commentary turns before it). Take the LAST such tool
    message and wrap its bare args as ``{"tool": ..., "args": ...}``.
    """
    # strict=False tolerates literal line breaks inside string values:
    # models write multi-line file contents that way constantly, and
    # discarding the whole turn for it taught them nothing. Escaping
    # as \n is still preferred, but no longer load-bearing.
    decoder = json.JSONDecoder(strict=False)
    pos = 0
    while True:
        start = text.find("{", pos)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict) and ("tool" in obj or "final" in obj):
            return obj
        pos = start + 1
    # Template-style fallback: last `assistant to=<tool>` message.
    candidate = None
    for match in _TEMPLATE_TOOL_RE.finditer(text):
        tool = match.group(1)
        if tool in _TEMPLATE_NON_TOOLS:
            continue
        try:
            args, _ = decoder.raw_decode(text[match.end() - 1:])
        except json.JSONDecodeError:
            continue
        if isinstance(args, dict):
            candidate = {"tool": tool, "args": args}
    if candidate is not None:
        return candidate
    raise ValueError("no JSON object in reply")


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
        if agents_root is None:
            agents_root = Path.home() / ".local" / "share" / "orchestrator" / "agents"
        self.agents_root = Path(agents_root)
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
            else:
                self.store.append_message(job_id, ChatMessage("system", DEFAULT_SYSTEM_PROMPT))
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
                result = self._dispatch(job, sandbox, str(action.get("tool", "")),
                                        action.get("args") if isinstance(action.get("args"), dict) else {})
                self.store.append_message(job_id, ChatMessage(
                    "tool", _truncate(json.dumps(result, default=str, ensure_ascii=False)),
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
        if reply_obj.prompt_tokens is not None:
            # Latest real context size, for the dashboard's Agents table.
            ctx.state["context_tokens"] = reply_obj.prompt_tokens
        self.store.set_ml_context(job_id, ctx)

    def _wire_messages(self, job_id: str, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Resolve stored image path references to data URIs for sending.

        The store keeps ``{"path": ..., "media_type": ...}`` (relative to
        the job's workspace); the backend wants a ``data:`` URL. Messages
        without path references pass through unchanged.

        Only the most recent ``MAX_WIRE_IMAGES`` image attachments are
        sent as data URIs; older ones are dropped from the wire copy
        (the stored ``[image: path]`` marker remains). Without eviction
        every band/crop read stays in the prompt forever -- a 35-image
        run reached 133k prompt tokens and a ~16MB request body, which
        the server rejects (413) and which squats the shared KV pool
        long after the image was used. The agent re-reads with
        ``read_image`` if it needs to look at an older image again.
        """
        workspace = self.agents_root / job_id / "workspace"
        # Only images still in the agent's pool go out as data URIs.
        # Evicted attachments keep their "[image: path]" marker text
        # but lose the pixels -- the agent re-reads with read_image if
        # it needs to look at one again. Without the pool, every band
        # and crop read stayed in the prompt forever (133k tokens and
        # a ~16MB request body on one real page).
        pool = self.store.get_ml_context(job_id).state.get("image_pool") or []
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
                    data = (workspace / image["path"]).read_bytes()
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
        self._collect_child_outputs(job)
        if not job.is_terminal:
            self._transition(job.id, JobStatus.SUCCEEDED)

    def _collect_child_outputs(self, job: Job) -> None:
        """Copy a finished child's workspace into its parent's workspace.

        Children run in isolated workspaces the parent cannot see, so on
        success their files land in the parent's ``children/<job_id>/``
        where the parent can read_file them (e.g. a panel SVG to stitch).
        Best-effort: a collection failure must not fail a job that just
        succeeded. Only the child's own files are copied -- its own
        ``children/`` subdirs hold its children's outputs, not its own.
        """
        if not job.parent_job_id:
            return
        try:
            parent = self.store.get_job(job.parent_job_id)
        except Exception:
            return
        if parent.kind is not JobKind.ML:
            return
        src = self.agents_root / job.id / "workspace"
        dst = self.agents_root / parent.id / "workspace" / "children" / job.id
        if not src.is_dir():
            return
        try:
            for path in sorted(src.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(src)
                if rel.parts and rel.parts[0] == "children":
                    continue
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        except OSError:
            return

    def _allowed(self, job: Job, tool: str) -> bool:
        allowed = job.spec.allowed_tools
        if not allowed:
            return tool in TOOL_NAMES
        return tool in allowed or TOOL_ALIASES.get(tool) in allowed or tool in TOOL_ALIASES

    def _workspace_path(self, workspace: Path, rel: str) -> Path:
        if not isinstance(rel, str) or not rel.strip():
            raise ValueError("path must be a non-empty string")
        if Path(rel).is_absolute():
            raise ValueError("path must be relative to /workspace")
        target = (workspace / rel).resolve()
        if target != workspace.resolve() and workspace.resolve() not in target.parents:
            raise ValueError(f"path escapes /workspace: {rel!r}")
        return target

    # -- tools ---------------------------------------------------------------

    def _dispatch(self, job: Job, sandbox: Sandbox, tool: str, args: dict) -> dict:
        if not self._allowed(job, tool):
            allowed = job.spec.allowed_tools or TOOL_NAMES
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
        target = self._workspace_path(sandbox.workspace, args["path"])
        content = str(args["content"])
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if args.get("append") else "w"
        with target.open(mode, encoding="utf-8") as fh:
            fh.write(content)
        return {"ok": True, "path": args["path"], "bytes": len(content.encode()),
                "append": bool(args.get("append"))}

    def _tool_read_file(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        target = self._workspace_path(sandbox.workspace, args["path"])
        if not target.is_file():
            return {"error": f"no such file: {args['path']}"}
        lines = target.read_text(errors="replace").splitlines(keepends=True)
        try:
            # `offset` is accepted as an alias for start_line: models guess
            # it naturally, and silently ignoring it just re-serves the
            # same truncated head of the file.
            start = max(0, int(args.get("start_line", args.get("offset", 0)) or 0))
            max_lines = args.get("max_lines")
            max_lines = max(1, int(max_lines)) if max_lines is not None else None
        except (TypeError, ValueError):
            return {"error": "start_line / offset / max_lines must be integers"}
        window = lines[start:] if max_lines is not None else lines[start:]
        body = "".join(window)
        result: dict[str, Any] = {"path": args["path"], "content": body,
                                  "lines": len(lines)}
        if start or max_lines is not None:
            result["start_line"] = start
            result["returned_lines"] = len(window)
        if len(body) > MAX_TOOL_OUTPUT_CHARS // 2:
            # Say so plainly, and exactly where to resume: the next call
            # should use this start_line (re-reading the partial line is
            # harmless). Without this the agent re-reads the same head.
            result["truncated"] = True
            result["total_chars"] = len(body)
        # Cap the content *inside* the result so the whole serialized
        # result stays under MAX_TOOL_OUTPUT_CHARS: the loop truncates
        # serialized tool results, and a hint cut off by that truncation
        # is worse than no hint at all. Shrink until it fits (JSON
        # escaping of newlines can double the serialized size).
        while len(json.dumps(result, ensure_ascii=False)) > MAX_TOOL_OUTPUT_CHARS \
                and len(result["content"]) > 100:
            result["content"] = result["content"][: len(result["content"]) // 2]
            result["truncated"] = True
            result["next_start_line"] = start + result["content"].count("\n")
        return result

    _IMAGE_MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                          ".png": "image/png", ".webp": "image/webp"}

    # -- image pool ----------------------------------------------------------
    # The agent manages a fixed pool of IMAGE_POOL_SIZE slots. Only
    # pooled images are sent as data URIs (see _wire_messages); the
    # pool lives in ctx.state["image_pool"] as a list of IMAGE_POOL_SIZE
    # entries (None or {"path", "media_type", "comment"}).
    def _pool(self, job_id: str) -> list:
        pool = self.store.get_ml_context(job_id).state.get("image_pool")
        if not isinstance(pool, list) or len(pool) != IMAGE_POOL_SIZE:
            return [None] * IMAGE_POOL_SIZE
        return list(pool)

    def _save_pool(self, job_id: str, pool: list) -> None:
        ctx = self.store.get_ml_context(job_id)
        ctx.state["image_pool"] = pool
        self.store.set_ml_context(job_id, ctx)

    @staticmethod
    def _pool_summary(pool: list) -> list[dict]:
        return [{"slot": i + 1, "path": e["path"], "comment": e.get("comment") or ""}
                for i, e in enumerate(pool) if isinstance(e, dict) and e]

    def _tool_read_image(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        target = self._workspace_path(sandbox.workspace, args["path"])
        media_type = self._IMAGE_MEDIA_TYPES.get(target.suffix.lower())
        if media_type is None:
            return {"error": f"not a viewable image: {args['path']!r} "
                             f"(supported: {', '.join(sorted(self._IMAGE_MEDIA_TYPES))})"}
        if not target.is_file():
            return {"error": f"no such file: {args['path']}"}
        pool = self._pool(job.id)
        rel = str(Path(args["path"]))
        slot = args.get("slot")
        if slot is not None:
            try:
                slot = int(slot)
            except (TypeError, ValueError):
                return {"error": "slot must be an integer 1..10"}
            if not 1 <= slot <= IMAGE_POOL_SIZE:
                return {"error": f"slot must be 1..{IMAGE_POOL_SIZE}, got {slot}"}
            existing = pool[slot - 1]
            if isinstance(existing, dict) and existing and existing.get("path") != rel:
                return {"error": f"slot {slot} already holds {existing['path']}; "
                                 "evict it with evict_image first, or pick a free slot"}
            if isinstance(existing, dict) and existing and existing.get("path") == rel:
                return {"ok": True, "path": rel, "slot": slot,
                        "note": "already in the pool; no change",
                        "pool": self._pool_summary(pool)}
        else:
            free = [i for i, e in enumerate(pool) if not (isinstance(e, dict) and e)]
            if not free:
                return {"error": f"image pool is full ({IMAGE_POOL_SIZE}/{IMAGE_POOL_SIZE}). "
                                 "Evict some slots with evict_image first -- evict several "
                                 "at once, not one by one (each single eviction breaks the "
                                 "cached prompt prefix and costs a full re-evaluation). "
                                 f"Current pool: {self._pool_summary(pool)}"}
            slot = free[0] + 1
        pool[slot - 1] = {"path": rel, "media_type": media_type,
                          "comment": str(args.get("comment") or "")}
        self._save_pool(job.id, pool)
        # Attach the image as a user message so it lands in the next turn's
        # context; the inline result only confirms the attachment.
        self.store.append_message(job.id, ChatMessage(
            "user", f"[image: {rel}] (pool slot {slot})",
            images=({"path": rel, "media_type": media_type, "slot": slot},)))
        return {"ok": True, "path": rel, "slot": slot,
                "bytes": target.stat().st_size, "media_type": media_type,
                "note": f"image in pool slot {slot}; visible from your next turn",
                "pool": self._pool_summary(pool)}

    def _tool_evict_image(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        """Evict pooled images. Batch evictions in ONE call.

        Each eviction changes the prompt prefix, so evicting one image
        at a time makes the server re-evaluate the prompt on every
        turn. Evict several slots together (or {"all": true}) so the
        prefix breaks only once.
        """
        pool = self._pool(job.id)
        if args.get("all"):
            wanted = list(range(1, IMAGE_POOL_SIZE + 1))
        elif args.get("slots") is not None:
            try:
                wanted = [int(s) for s in args["slots"]]
            except (TypeError, ValueError):
                return {"error": "slots must be a list of integers 1..10"}
        elif args.get("slot") is not None:
            try:
                wanted = [int(args["slot"])]
            except (TypeError, ValueError):
                return {"error": "slot must be an integer 1..10"}
        else:
            return {"error": "evict_image needs 'slots' (list), 'slot' (int), or 'all': true"}
        evicted, free = [], []
        for slot in wanted:
            if not 1 <= slot <= IMAGE_POOL_SIZE:
                return {"error": f"slot must be 1..{IMAGE_POOL_SIZE}, got {slot}"}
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
        """Read another ML job's trace -- database values only.

        The trace is the target job's persisted ML context: every message
        in order (system/user prompts, canonical assistant actions, tool
        results) plus the raw-reply reasoning trace per turn
        (``ctx.state["trace"]``). Nothing is fetched from any gateway or
        log file.

        Modes:
        - ``{"overview": true}``: compact index only -- turn/message
          counts, totals, and one row per turn (action, prompt/completion
          tokens, reply/reasoning lengths). No dump is written.
        - Spans (``start_turn``/``end_turn`` for the trace,
          ``start_message``/``end_message`` for the conversation, both
          1-based inclusive): return just that slice inline.
        - ``dump`` (default true, except in overview mode) writes the
          requested slice (or the full trace) to ``traces/<job_id>.<ext>``
          -- or ``dump_to`` when given -- and returns its path. The
          inline ``trace`` field is truncated either way.
        """
        target_id = str(args.get("job_id", ""))
        if not target_id:
            return {"error": "read_trace requires args.job_id"}
        if target_id == job.id:
            return {"error": "read_trace cannot read your own trace; use your conversation"}
        fmt = str(args.get("format", "json")).lower()
        if fmt not in ("json", "text"):
            return {"error": f"format must be 'json' or 'text', got {fmt!r}"}
        try:
            target = self.store.get_job(target_id)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
        if target.kind is not JobKind.ML:
            return {"error": f"job {target_id} is a {target.kind.value} job; "
                             "only ML jobs have traces"}
        ctx = self.store.get_ml_context(target_id)
        all_trace = ctx.state.get("trace", [])

        def _slice(items: list, start: Any, end: Any) -> list:
            try:
                lo = int(start) - 1 if start is not None else 0
                hi = int(end) if end is not None else len(items)
            except (TypeError, ValueError):
                raise ValueError("span bounds must be integers")
            return items[max(0, lo):max(lo, min(hi, len(items)))]

        # -- overview: counts + one index row per turn ---------------------
        if args.get("overview") and not any(
                args.get(k) is not None
                for k in ("start_turn", "end_turn", "start_message", "end_message")):
            index = [{
                "turn": e.get("turn"), "action": e.get("action"),
                "prompt_tokens": e.get("prompt_tokens"),
                "completion_tokens": e.get("completion_tokens"),
                "reply_chars": len(e.get("reply") or ""),
                "reasoning_chars": len(e.get("reasoning") or ""),
            } for e in all_trace]
            summary = {
                "job_id": target.id, "name": target.name,
                "status": target.status.value, "model": target.spec.model,
                "summary": ctx.summary, "version": ctx.version,
                "turns": len(all_trace), "messages": len(ctx.messages),
                "context_tokens": ctx.state.get("context_tokens"),
                "total_prompt_tokens": sum(e.get("prompt_tokens") or 0 for e in all_trace),
                "total_completion_tokens": sum(e.get("completion_tokens") or 0
                                                for e in all_trace),
                "index": index,
            }
            if fmt == "json":
                return {"ok": True, **summary}
            lines = [f"job {target.id} ({target.name}) status={target.status.value} "
                     f"model={target.spec.model} turns={len(all_trace)} "
                     f"messages={len(ctx.messages)} "
                     f"context_tokens={summary['context_tokens']} "
                     f"total_prompt_tokens={summary['total_prompt_tokens']} "
                     f"total_completion_tokens={summary['total_completion_tokens']}"]
            if summary["summary"]:
                lines.append(f"summary: {summary['summary']}")
            for row in index:
                lines.append(
                    f"  turn {row['turn']}: action={row['action']} "
                    f"prompt_tokens={row['prompt_tokens']} "
                    f"completion_tokens={row['completion_tokens']} "
                    f"reply_chars={row['reply_chars']} "
                    f"reasoning_chars={row['reasoning_chars']}")
            return {"ok": True, "job_id": target.id, "name": target.name,
                    "status": target.status.value, "turns": len(all_trace),
                    "messages": len(ctx.messages),
                    "context_tokens": summary["context_tokens"],
                    "trace": _truncate("\n".join(lines))}

        # -- detail: (possibly spanned) messages + trace -------------------
        try:
            messages = _slice(ctx.messages, args.get("start_message"),
                              args.get("end_message"))
            trace = _slice(all_trace, args.get("start_turn"), args.get("end_turn"))
        except ValueError as e:
            return {"error": str(e)}
        record = {
            "job_id": target.id, "name": target.name, "status": target.status.value,
            "model": target.spec.model, "summary": ctx.summary, "version": ctx.version,
            "messages": [m.to_dict() for m in messages],
            "trace": trace,
        }
        if fmt == "json":
            text = json.dumps(record, ensure_ascii=False, indent=2)
        else:
            lines = [f"job {record['job_id']} ({record['name']}) "
                     f"status={record['status']} model={record['model']} "
                     f"version={record['version']}"]
            if record["summary"]:
                lines.append(f"summary: {record['summary']}")
            for m in messages:
                suffix = f" [images: {', '.join(i.get('path', '?') for i in m.images)}]" \
                    if m.images else ""
                lines.append(f"{m.role}: {m.content}{suffix}")
            if trace:
                lines.append("--- raw reply trace (reasoning + verbatim replies) ---")
                for entry in trace:
                    meta = ""
                    if entry.get("prompt_tokens") is not None:
                        meta += f" prompt_tokens={entry['prompt_tokens']}"
                    if entry.get("completion_tokens") is not None:
                        meta += f" completion_tokens={entry['completion_tokens']}"
                    lines.append(f"[turn {entry.get('turn')}] action={entry.get('action')}{meta}")
                    if entry.get("reasoning"):
                        lines.append(f"  reasoning: {entry['reasoning']}")
                    lines.append(f"  reply: {entry.get('reply', '')}")
            text = "\n".join(lines)
        result: dict[str, Any] = {
            "ok": True, "job_id": target.id, "name": target.name,
            "status": target.status.value, "messages": len(messages),
            "trace_entries": len(trace), "format": fmt,
            "trace": _truncate(text)}
        if args.get("dump", True):
            dump_to = args.get("dump_to")
            if dump_to:
                try:
                    dest = self._workspace_path(sandbox.workspace, str(dump_to))
                except ValueError as e:
                    return {"error": str(e)}
            else:
                dest = sandbox.workspace / "traces" / f"{target_id}.{'json' if fmt == 'json' else 'txt'}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            result["path"] = str(dest.relative_to(sandbox.workspace))
        return result

    def _tool_exec(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        result: ExecResult = sandbox.exec(str(args["command"]),
                                          timeout_s=float(args.get("timeout_s", self.default_timeout_s)))
        return {"returncode": result.returncode, "timed_out": result.timed_out,
                "stdout": _truncate(result.stdout), "stderr": _truncate(result.stderr)}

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
                "stdout": _truncate(proc.stdout), "stderr": _truncate(proc.stderr),
                "ok": proc.returncode == 0}

    def _tool_crop(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        """1:1 detail crop from the original scan, deskewed, JPEG q95.

        Forms (exactly one): ``{"band": N}`` (whole band N, 0-based, from
        meta.json), ``{"name", "x0", "y0", "x1", "y1"}`` (single crop),
        or ``{"specs": [{"name", "x0", "y0", "x1", "y1"}, ...]}``
        (batched, one deskew pass). ``pad`` (default 40) adds px on all
        sides; ``out_dir`` defaults to ``work/<stem>/crops``.
        """
        stage = self._stages.get(job.id)
        if stage is None or stage.scan is None:
            return {"error": "crop needs a staged scan (cookbook stage)"}
        argv = [str(stage.scan)]
        try:
            pad = int(args.get("pad", 40))
        except (TypeError, ValueError):
            return {"error": "pad must be an integer"}
        argv += ["--pad", str(pad)]
        out_dir = args.get("out_dir") or f"work/{stage.stem or ''}/crops"
        try:
            out_host = self._workspace_path(sandbox.workspace, str(out_dir))
        except ValueError as e:
            return {"error": str(e)}
        argv += ["--out-dir", str(out_host)]
        if "band" in args:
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
                try:
                    argv += ["--spec",
                             f"{spec['name']}:{int(spec['x0'])}:{int(spec['y0'])}:"
                             f"{int(spec['x1'])}:{int(spec['y1'])}"]
                except (KeyError, TypeError, ValueError):
                    return {"error": f"bad spec (needs name/x0/y0/x1/y1): {spec!r}"}
        elif all(k in args for k in ("x0", "y0", "x1", "y1")):
            try:
                argv += [str(int(args[k])) for k in ("x0", "y0", "x1", "y1")]
            except (TypeError, ValueError):
                return {"error": "x0/y0/x1/y1 must be integers"}
            argv += ["--name", str(args.get("name") or f"crop_{args['x0']}_{args['y0']}_{args['x1']}_{args['y1']}")]
        else:
            return {"error": "crop needs 'band', 'specs', or x0/y0/x1/y1"}
        result = self._run_tool_script(job, sandbox, "crop.py", argv)
        if result.get("ok"):
            result["out_dir"] = str(out_dir)
        return result

    def _tool_validate(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        """Structural check of a transcription JSON (toolkit/validate.py).

        Returns the validator's stdout (word counts, confidence
        percentages, structural errors) and ``ok``. ``strict`` also
        gates on the hard bar (>=90% certain, <=5% uncertain, <=5%
        gave_up); the ~95% figure is an aim, never a gate.
        """
        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            return {"error": "validate requires args.path"}
        try:
            target = self._workspace_path(sandbox.workspace, path)
        except ValueError as e:
            return {"error": str(e)}
        if not target.is_file():
            return {"error": f"no such file: {path}"}
        argv = [str(target)]
        if args.get("strict"):
            argv.append("--strict")
        return self._run_tool_script(job, sandbox, "validate.py", argv)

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
        try:
            target = self._workspace_path(sandbox.workspace, path)
        except ValueError as e:
            return {"error": str(e)}
        if not target.is_file():
            return {"error": f"no such file: {path}"}
        if args.get("out"):
            out = str(args["out"])
        else:  # next to the source: work/.../band00.jpg -> band00.binarize.jpg
            out = str(target.with_name(f"{target.stem}.{kind}.jpg")
                      .relative_to(sandbox.workspace))
        try:
            out_host = self._workspace_path(sandbox.workspace, out)
        except ValueError as e:
            return {"error": str(e)}
        result = self._run_tool_script(
            job, sandbox, "make_view.py",
            [str(target), "--kind", kind, "--out", str(out_host)])
        if result.get("ok"):
            result["out"] = str(out)
        return result

    def _tool_spawn_cpu_job(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        spec_dict = args.get("spec")
        if not isinstance(spec_dict, dict):
            return {"error": "spawn_cpu_job requires args.spec, a CPUJobSpec JSON object"}
        try:
            cpu_spec = CPUJobSpec.from_dict(spec_dict)
        except Exception as e:
            return {"error": f"invalid CPUJobSpec: {e}"}
        # Stage relative paths into the agent's workspace: the executor
        # resolves them against its own base dir, so without this the pod
        # would upload the wrong files and downloads would land outside
        # the sandbox the agent stitches in. Absolute paths pass through.
        if cpu_spec.upload and not Path(cpu_spec.upload).is_absolute():
            cpu_spec = replace(cpu_spec, upload=str(sandbox.workspace / cpu_spec.upload))
        if cpu_spec.downloads:
            cpu_spec = replace(cpu_spec, downloads=tuple(
                replace(d, local=str(sandbox.workspace / d.local))
                if not Path(d.local).is_absolute() else d
                for d in cpu_spec.downloads))
        child = self.store.create_job(cpu_spec, owner_id=job.owner_id,
                                      parent_job_id=job.id)
        return {"ok": True, "job_id": child.id, "name": child.name,
                "status": child.status.value}

    def _ml_depth(self, job: Job) -> int:
        """Count ML ancestors: a root job has depth 0, its ML child 1."""
        depth = 0
        seen = {job.id}
        current = job
        while current.parent_job_id and current.parent_job_id not in seen:
            seen.add(current.parent_job_id)
            try:
                parent = self.store.get_job(current.parent_job_id)
            except Exception:
                break
            if parent.kind is JobKind.ML:
                depth += 1
            current = parent
        return depth

    def _tool_spawn_ml_job(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        spec_dict = args.get("spec")
        if not isinstance(spec_dict, dict):
            return {"error": "spawn_ml_job requires args.spec, an MLJobSpec JSON object"}
        spec_dict = dict(spec_dict)
        # Long prompts belong in a workspace file, not inside a JSON
        # string: relaying multi-KB text (e.g. a previous panel's SVG)
        # through JSON quoting is how replies get discarded.
        prompt_file = args.get("prompt_file")
        if prompt_file:
            if "prompt" in spec_dict:
                return {"error": "spawn_ml_job: pass prompt_file or spec.prompt, not both"}
            try:
                target = self._workspace_path(sandbox.workspace, str(prompt_file))
                spec_dict["prompt"] = target.read_text(encoding="utf-8")
            except Exception as e:
                return {"error": f"cannot read prompt_file {prompt_file!r}: {e}"}
        try:
            ml_spec = MLJobSpec.from_dict(spec_dict)
        except Exception as e:
            return {"error": f"invalid MLJobSpec: {e}"}
        if self._ml_depth(job) >= MAX_ML_SPAWN_DEPTH:
            return {"error": f"ML spawn depth cap reached ({MAX_ML_SPAWN_DEPTH}); "
                             "this job may not spawn further ML jobs"}
        # The child has its own isolated workspace, so there is nothing to
        # stage; the parent's prompt is the only channel to it.
        child = self.store.create_job(ml_spec, owner_id=job.owner_id,
                                      parent_job_id=job.id,
                                      name=args.get("name"))
        return {"ok": True, "job_id": child.id, "name": child.name,
                "status": child.status.value}

    def _tool_job_status(self, job: Job, sandbox: Sandbox, args: dict) -> dict:
        child_id = str(args.get("job_id", ""))
        child = self.store.get_job(child_id)  # JobNotFoundError -> dispatch error
        if child.parent_job_id != job.id:
            return {"error": f"job {child_id} is not a child of this agent job"}
        # wait_s blocks inside the tool instead of burning a turn per
        # poll: the agent asks once and gets the status after the wait.
        waited = 0.0
        try:
            waited = max(0.0, min(60.0, float(args.get("wait_s", 0) or 0)))
        except (TypeError, ValueError):
            return {"error": "wait_s must be a number"}
        if waited:
            time.sleep(waited)
            child = self.store.get_job(child_id)
        return {"job_id": child.id, "name": child.name, "kind": child.kind.value,
                "status": child.status.value, "progress_pct": child.progress_pct,
                "instance_id": child.instance_id, "error": child.error,
                "waited_s": waited}

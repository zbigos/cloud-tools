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

import json
import shutil
import time
import urllib.error
from dataclasses import replace
import urllib.request
from collections.abc import Callable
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

DEFAULT_SYSTEM_PROMPT = """You are an autonomous agent working inside a sealed local sandbox.

Your whole reply each turn is exactly ONE JSON object -- one message, no
prose, no commentary, nothing before or after it:
    {"tool": "<name>", "args": {...}}   to use a tool
    {"final": "<summary>"}             when the task is complete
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
- read_file {"path": ...}
- exec {"command": ..., "timeout_s": 60} -- run a shell command inside
  the sandbox. Keep commands short and bounded.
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

TOOL_NAMES = ("write_file", "read_file", "exec", "report_status",
              "send_message", "spawn_cpu_job", "spawn_ml_job", "job_status")
# MLJobSpec.allowed_tools may use the older short name for spawning.
TOOL_ALIASES = {"cpu_job": "spawn_cpu_job", "ml_job": "spawn_ml_job"}

# How many ML generations below a root job may spawn further ML jobs:
# root -> child -> grandchild is allowed; the grandchild may not spawn.
MAX_ML_SPAWN_DEPTH = 2


# ---------------------------------------------------------------- backends --

class ChatBackend(Protocol):
    def complete(self, messages: list[ChatMessage], *, model: str | None = None) -> str:
        """Return the model's raw reply text for the given conversation."""
        ...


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

    def complete(self, messages: list[ChatMessage], *, model: str | None = None) -> str:
        payload: dict[str, Any] = {
            "model": model or "glimmer-1.5",
            # Tool results must carry their name: llama.cpp's chat template
            # rejects a tool message with neither a name nor a tool_call_id.
            "messages": [{"role": m.role, "content": m.content,
                          **({"name": m.name} if m.name else {})} for m in messages],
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
                     **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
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
            except urllib.error.URLError as e:
                if attempt < 2:
                    last_error = e
                    continue
                raise RuntimeError(f"chat backend unreachable at {self.base_url}: {e.reason}") from e
        else:  # pragma: no cover - loop always breaks or raises
            raise RuntimeError(f"chat backend failed: {last_error}")
        try:
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"unexpected chat backend response: {str(body)[:300]!r}") from e


@dataclass
class ScriptedBackend:
    """Replays canned replies in order; for tests and local demos."""

    replies: list[str]
    calls: list[list[ChatMessage]] = field(default_factory=list)
    _index: int = field(default=0, repr=False)

    def complete(self, messages: list[ChatMessage], *, model: str | None = None) -> str:
        self.calls.append(list(messages))
        if self._index >= len(self.replies):
            raise RuntimeError("ScriptedBackend: no more canned replies")
        reply = self.replies[self._index]
        self._index += 1
        return reply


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
    return ("a JSON object was present but none parsed as an action "
            '{"tool": ...} / {"final": ...}. Common causes: literal line '
            "breaks inside string values (escape them as \\n), prose or "
            "other text around the JSON, or more than one message. Send "
            "exactly one JSON object, nothing before or after it.")


def _extract_json(text: str) -> Any:
    """Pull the first *action* JSON object out of a model reply.

    With ``reasoning_format: "none"`` the reply is raw generation text:
    it may echo the prompt (including example JSON skeletons that are
    not valid JSON) and carry chat-template control tokens before the
    real action. Scan every ``{`` and return the first object that
    decodes and looks like an action -- ``{"tool": ...}`` or
    ``{"final": ...}``.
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
            raise ValueError("no JSON object in reply")
        try:
            obj, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict) and ("tool" in obj or "final" in obj):
            return obj
        pos = start + 1


class AgentRuntime:
    """Runs one ML job: model turns <-> sandbox tools <-> orchestrator."""

    def __init__(self, store: JobStore, router: Router, *, backend: ChatBackend,
                 transition: Callable[..., Job] | None = None,
                 notify_progress: Callable[[str, float], Job] | None = None,
                 sandbox_factory: Callable[[Path], Sandbox] | None = None,
                 agents_root: Path | str | None = None,
                 default_timeout_s: float = 60.0) -> None:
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

    # -- main loop -----------------------------------------------------------

    def run(self, job_id: str) -> Job:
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
        sandbox = self._sandbox_factory(workspace)
        turn = 0
        while True:
            # Re-read the spec each turn so an operator can adjust it
            # (e.g. raise max_turns) on a job that is already running.
            job = self.store.get_job(job_id)
            spec = job.spec
            if spec.max_turns is not None and turn >= spec.max_turns:
                return self._fail(job, f"max_turns ({spec.max_turns}) exceeded")
            try:
                reply = self.backend.complete(ctx.messages, model=spec.model)
            except Exception as e:  # backend down, script exhausted, ...
                return self._fail(job, f"chat backend error: {e}")
            turn += 1
            try:
                action = _extract_json(reply)
            except ValueError:
                # Store a marker, not the raw reply: raw generations carry
                # chat-template control tokens and prompt echoes that the
                # model then imitates in later turns.
                self.store.append_message(job_id, ChatMessage(
                    "assistant", "[reply discarded: not a single JSON action]"))
                self.store.append_message(job_id, ChatMessage(
                    "tool", f"error: {_parse_error_hint(reply)}", name="parse"))
                ctx = self.store.get_ml_context(job_id)
                continue
            # Store the canonical action, not the raw reply (see above).
            self.store.append_message(job_id, ChatMessage(
                "assistant", json.dumps(action, default=str)))
            if isinstance(action, dict) and "final" in action:
                self._finish(job, str(action["final"]))
                return self.store.get_job(job_id)
            if isinstance(action, dict) and "tool" in action:
                result = self._dispatch(job, sandbox, str(action.get("tool", "")),
                                        action.get("args") if isinstance(action.get("args"), dict) else {})
                self.store.append_message(job_id, ChatMessage(
                    "tool", _truncate(json.dumps(result, default=str)),
                    name=str(action.get("tool", ""))))
            else:
                self.store.append_message(job_id, ChatMessage(
                    "tool", 'error: expected {"tool": ..., "args": {...}} or {"final": ...}',
                    name="parse"))
            ctx = self.store.get_ml_context(job_id)

    # -- helpers -------------------------------------------------------------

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
            return {"error": f"tool {tool!r} is not allowed for this job"}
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
        return {"path": args["path"], "content": _truncate(target.read_text(errors="replace"))}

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

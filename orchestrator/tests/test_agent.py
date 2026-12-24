import json
import subprocess
import time
from pathlib import Path


from orchestrator import JobStore
from orchestrator.agent.runtime import AgentRuntime, ScriptedBackend
from orchestrator.ml import MLContext, MLJobSpec
from orchestrator.notifications import Router
from orchestrator.agent.sandbox import ExecResult
from orchestrator.schema import JobKind, JobStatus
from orchestrator.server import DryRunBackend, OrchestratorApp


class FakeSandbox:
    """Runs commands locally in the workspace dir; confinement is tested
    separately against the real bwrap backend."""

    def __init__(self, workspace, ro_binds=()):
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.ro_binds = list(ro_binds)
        self.commands = []

    def exec(self, command, *, timeout_s=60.0):
        self.commands.append(command)
        try:
            proc = subprocess.run(["sh", "-c", command], cwd=self.workspace,
                                  capture_output=True, text=True, timeout=timeout_s)
            return ExecResult(proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired as e:
            return ExecResult(-1, e.stdout or "", e.stderr or "", timed_out=True)


def _runtime(tmp_path, replies, **kw):
    store = JobStore(tmp_path / "jobs.db")
    backend = ScriptedBackend(replies)
    runtime = AgentRuntime(
        store, Router(store), backend=backend,
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents", **kw)
    return store, backend, runtime


def _ml_job(store, **kw):
    return store.create_job(MLJobSpec(prompt="do a thing", model="glimmer-1.5", **kw),
                            owner_id="operator")


def test_agent_writes_exec_reports_and_finishes(tmp_path):
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "starting work", "progress_pct": 10}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "hello.py", "content": "print('hi from sandbox')\n"}}),
        json.dumps({"tool": "exec", "args": {"command": "python3 hello.py"}}),
        json.dumps({"final": "rendered and verified"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store)
    done = runtime.run(job.id)

    assert done.status is JobStatus.SUCCEEDED
    assert (tmp_path / "agents" / job.id / "workspace" / "hello.py").exists()
    ctx = store.get_ml_context(job.id)
    assert ctx.summary == "rendered and verified"
    assert ctx.state["status_reports"][0]["message"] == "starting work"
    assert done.progress_pct == 10
    events = [n.event for n in store.list_notifications(limit=20)]
    assert "agent_status" in events
    # system + user seeded, then one assistant/tool pair per turn
    assert [m.role for m in ctx.messages[:2]] == ["system", "user"]
    assert backend.calls[0][1].content == "do a thing"


def test_history_stores_canonical_actions_not_raw_reply(tmp_path):
    # Raw generations carry control tokens / prompt echoes; storing them
    # makes the model imitate the noise. History must hold clean JSON.
    replies = [
        ' to=self< |message|>thinking aloud...< |start|>assistant to=user< |message|>'
        + json.dumps({"tool": "report_status",
                      "args": {"message": "hi", "progress_pct": 1}}) + "< |eot|>",
        "no json here at all, sorry",
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    assistant = [m.content for m in store.get_ml_context(job.id).messages
                 if m.role == "assistant"]
    assert assistant[0] == json.dumps({"tool": "report_status",
                                       "args": {"message": "hi", "progress_pct": 1}})
    assert assistant[1] == "[reply discarded: not a single JSON action]"
    parse_errors = [m.content for m in store.get_ml_context(job.id).messages
                    if m.role == "tool" and m.name == "parse"]
    assert "no JSON object found" in parse_errors[0]


def test_write_file_append_mode(tmp_path):
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "big.py", "content": "line1\n"}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "big.py", "content": "line2\n", "append": True}}),
        json.dumps({"final": "built"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    assert (tmp_path / "agents" / job.id / "workspace" / "big.py").read_text() \
        == "line1\nline2\n"


def test_agent_spawns_cpu_job_as_child(tmp_path):
    spec = {"shape": "cpu3c-2", "image": "python:3.12-slim",
            "command": "python3 raytracer.py --width 320 --height 180",
            "upload": ".", "downloads": [{"remote": "out.ppm", "local": "out.ppm"}]}
    replies = [
        json.dumps({"tool": "spawn_cpu_job", "args": {"spec": spec}}),
        # job_status needs the id the spawn returned; script a follow-up via a
        # second backend run is overkill -- instead finish and inspect below.
        json.dumps({"final": "spawned"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store)
    done = runtime.run(job.id)

    assert done.status is JobStatus.SUCCEEDED
    children = [j for j in store.list_jobs() if j.parent_job_id == job.id]
    assert len(children) == 1
    assert children[0].kind.value == "cpu"
    assert children[0].spec.command == spec["command"]
    # the tool result carried the child id back to the model
    tool_msgs = [m for m in store.get_ml_context(job.id).messages if m.role == "tool"]
    assert children[0].id in tool_msgs[0].content


def test_spawn_cpu_job_stages_paths_beside_the_workspace(tmp_path: Path) -> None:
    spec = {"shape": "cpu3c-2", "image": "python:3.12-slim",
            "command": "python3 raytracer.py", "upload": ".",
            "downloads": [{"remote": "band0.ppm", "local": "band0.ppm"}]}
    store, backend, runtime = _runtime(
        tmp_path, [json.dumps({"tool": "spawn_cpu_job", "args": {"spec": spec}}),
                   json.dumps({"final": "done"})])
    job = _ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    child = [j for j in store.list_jobs() if j.parent_job_id == job.id][0]
    agent_dir = tmp_path / "agents" / job.id  # see cpu_files.py
    assert child.spec.upload == str(agent_dir / "outgoing" / child.id)
    assert child.spec.downloads[0].local == str(agent_dir / "incoming" / child.id / "0" / "band0.ppm")


def test_agent_invalid_cpu_spec_gets_error_and_recovers(tmp_path):
    replies = [
        json.dumps({"tool": "spawn_cpu_job", "args": {"spec": {"shape": "cpu3c-2"}}}),
        json.dumps({"final": "fixed the spec, done"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    assert store.list_jobs(kind=JobKind.CPU) == []


def test_agent_invalid_json_gets_error_and_recovers(tmp_path):
    store, backend, runtime = _runtime(tmp_path, ["not json at all",
                                                  json.dumps({"final": "ok"})])
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    roles = [m.role for m in store.get_ml_context(done.id).messages]
    assert roles.count("tool") == 1  # the parse-error feedback


def test_agent_disallowed_tool_is_rejected(tmp_path):
    replies = [
        json.dumps({"tool": "write_file", "args": {"path": "nope.txt", "content": "x"}}),
        json.dumps({"final": "accepted the restriction"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store, allowed_tools=("exec",))
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    assert not (tmp_path / "agents" / job.id / "workspace" / "nope.txt").exists()


def test_agent_path_escape_is_rejected(tmp_path):
    replies = [
        json.dumps({"tool": "write_file", "args": {"path": "../evil.txt", "content": "x"}}),
        json.dumps({"final": "stayed inside"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    assert not (tmp_path / "agents" / done.id / "evil.txt").exists()


def test_agent_max_turns_fails(tmp_path):
    replies = [json.dumps({"tool": "exec", "args": {"command": "true"}})] * 3
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store, max_turns=2)
    done = runtime.run(job.id)
    assert done.status is JobStatus.FAILED
    assert "max_turns" in (done.error or "")


def test_agent_resumes_from_existing_context(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    from orchestrator.ml import ChatMessage
    job = _ml_job(store)
    store.append_message(job.id, ChatMessage("system", "custom system"))
    store.append_message(job.id, ChatMessage("user", "custom prompt"))
    backend = ScriptedBackend([json.dumps({"final": "resumed"})])
    runtime = AgentRuntime(store, Router(store), backend=backend,
                           sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    # no re-seeding: the backend saw exactly the two pre-existing messages
    assert len(backend.calls[0]) == 2
    assert backend.calls[0][0].content == "custom system"


def test_scheduler_runs_ml_job_with_agent_runtime(tmp_path):
    from orchestrator.cpu_jobs.discover import ExternalPod
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          discover=lambda: [ExternalPod(
                              instance_id="real-1", name="podctl-glimmer-1.5",
                              status="running", shape="gpu:NVIDIA A40",
                              model="glimmer-1.5", cost_per_hr=0.59, provider="runpod")])
    app.agent_runtime = AgentRuntime(
        app.store, app.router,
        backend=ScriptedBackend([json.dumps({"final": "agent did it"})]),
        transition=app._transition, notify_progress=app.notify_progress,
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    app.store.create_job(MLJobSpec(prompt="answer", model="glimmer-1.5"), owner_id="operator")
    deadline = time.time() + 5
    while time.time() < deadline:
        app.tick()
        job = app.store.list_jobs()[0]
        if job.status is JobStatus.SUCCEEDED:
            break
        time.sleep(0.05)
    assert app.store.list_jobs()[0].status is JobStatus.SUCCEEDED
    assert app.state()["agents"][0]["turns"] >= 3


def test_http_backend_forwards_tool_message_name(monkeypatch):
    import urllib.request
    from orchestrator.agent.runtime import HttpChatBackend
    from orchestrator.ml import ChatMessage

    seen = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    def fake_urlopen(req, timeout=None):
        seen["payload"] = json.loads(req.data.decode())
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    reply = HttpChatBackend("http://127.0.0.1:9").complete(
        [ChatMessage("tool", '{"ok": true}', name="send_message")], model="m")
    assert reply.content == "ok" and reply.reasoning is None
    assert seen["payload"]["messages"] == [
        {"role": "tool", "content": '{"ok": true}', "name": "send_message"}]
    # Raw-text mode sidesteps llama-server's peg-native reasoning parser.
    assert seen["payload"]["reasoning_format"] == "none"


def test_extract_json_skips_prompt_echo_and_control_tokens():
    from orchestrator.agent.runtime import _extract_json
    raw = (
        'to=self< |message|># task ... {"tool": "<name>", "args": {...}} '
        '... {"shape": "cpu3c-2"}\n'
        '< |start|>assistant to=exec< |message|>'
        '{"tool": "exec", "args": {"command": "ls -la"}}< |eot|>'
    )
    assert _extract_json(raw) == {"tool": "exec", "args": {"command": "ls -la"}}
    assert _extract_json('```json\n{"final": "done"}\n```') == {"final": "done"}


def test_extract_json_accepts_chat_template_tool_form():
    """The model sometimes answers in chat-template style: self/commentary
    turns, then `assistant to=<tool>` with bare JSON args. Take the LAST
    tool message and wrap it as an action."""
    from orchestrator.agent.runtime import _extract_json
    raw = (
        ' to=self<|message|>Need read meta, vocabulary, schema, page.'
        '<|eom|><|start|>assistant to=commentary<|message|>'
        'Starting transcription — first reading the glossary.'
        '<|eom|><|start|>assistant to=read_file<|message|>{"path": "vocabulary.md"}'
    )
    assert _extract_json(raw) == {"tool": "read_file",
                                  "args": {"path": "vocabulary.md"}}
    # Spaced marker variant also accepted.
    assert _extract_json('< |start|>assistant to=read_file< |message|>{"path": "vocabulary.md"}') == {
        "tool": "read_file", "args": {"path": "vocabulary.md"}}
    # Wrapped form still wins over an earlier bare one.
    raw2 = ('<|start|>assistant to=read_file<|message|>{"path": "wrong.md"}\n'
            '{"tool": "crop", "args": {"band": 0}}')
    assert _extract_json(raw2) == {"tool": "crop", "args": {"band": 0}}


def test_http_backend_retries_5xx(monkeypatch):
    import urllib.error
    import urllib.request
    from orchestrator.agent.runtime import HttpChatBackend
    from orchestrator.ml import ChatMessage

    attempts = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "recovered"}}]}).encode()

    def fake_urlopen(req, timeout=None):
        attempts.append(1)
        if len(attempts) < 2:
            raise urllib.error.HTTPError(req.full_url, 500, "boom", {}, None)
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr("orchestrator.agent.backends.time.sleep", lambda s: None)
    assert HttpChatBackend("http://127.0.0.1:9").complete(
        [ChatMessage("user", "hi")]).content == "recovered"
    assert len(attempts) == 2


def test_http_backend_captures_reasoning_content(monkeypatch):
    import urllib.request
    from orchestrator.agent.runtime import HttpChatBackend
    from orchestrator.ml import ChatMessage

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {
                "content": '{"final": "done"}',
                "reasoning_content": "thinking about it"}}],
                "usage": {"prompt_tokens": 12345, "completion_tokens": 42,
                          "total_tokens": 12387}}).encode()

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: FakeResponse())
    reply = HttpChatBackend("http://127.0.0.1:9").complete(
        [ChatMessage("user", "hi")])
    assert reply.content == '{"final": "done"}'
    assert reply.reasoning == "thinking about it"
    assert reply.prompt_tokens == 12345 and reply.completion_tokens == 42


def test_runtime_records_raw_replies_and_reasoning_in_trace(tmp_path):
    class ReasoningBackend:
        def complete(self, messages, *, model=None, job_id=None):
            from orchestrator.agent.runtime import BackendReply
            return BackendReply(content='{"final": "done"}',
                                reasoning="first I check the layout")

    store = JobStore(tmp_path / "jobs.db")
    runtime = AgentRuntime(
        store, Router(store), backend=ReasoningBackend(),
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    job = _ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    trace = store.get_ml_context(job.id).state["trace"]
    assert len(trace) == 1 and trace[0]["turn"] == 1
    assert trace[0]["reasoning"] == "first I check the layout"
    assert trace[0]["reply"] == '{"final": "done"}'
    assert trace[0]["action"] == {"final": "done"}


def test_runtime_records_real_context_tokens(tmp_path):
    class UsageBackend:
        def complete(self, messages, *, model=None, job_id=None):
            from orchestrator.agent.runtime import BackendReply
            return BackendReply(content='{"final": "done"}', prompt_tokens=98765)

    store = JobStore(tmp_path / "jobs.db")
    runtime = AgentRuntime(
        store, Router(store), backend=UsageBackend(),
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    job = _ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    assert store.get_ml_context(job.id).state["context_tokens"] == 98765


def test_read_trace_overview_gives_counts_and_index(tmp_path):
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "one", "progress_pct": 10}}),
        json.dumps({"final": "first done"}),
        json.dumps({"tool": "read_trace",
                    "args": {"job_id": "__TARGET__", "format": "text",
                             "overview": True}}),
        json.dumps({"final": "reviewed"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    first = _ml_job(store)
    assert runtime.run(first.id).status is JobStatus.SUCCEEDED
    replies[2] = replies[2].replace("__TARGET__", first.id)
    second = _ml_job(store)
    assert runtime.run(second.id).status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(second.id).messages
               if m.name == "read_trace"]
    assert results
    assert "turns=2" in results[0].content and "turn 1" in results[0].content
    assert "turn 2" in results[0].content
    # overview writes no dump file
    assert not list((tmp_path / "agents" / second.id / "workspace" / "traces").glob("*"))


def test_read_trace_dump_to_custom_path(tmp_path):
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "one", "progress_pct": 10}}),
        json.dumps({"final": "first done"}),
        json.dumps({"tool": "read_trace",
                    "args": {"job_id": "__TARGET__", "format": "text",
                             "start_turn": 1, "end_turn": 1,
                             "dump_to": "deep-dive/turn1.txt"}}),
        json.dumps({"final": "reviewed"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    first = _ml_job(store)
    assert runtime.run(first.id).status is JobStatus.SUCCEEDED
    replies[2] = replies[2].replace("__TARGET__", first.id)
    second = _ml_job(store)
    assert runtime.run(second.id).status is JobStatus.SUCCEEDED
    dumped = tmp_path / "agents" / second.id / "workspace" / "deep-dive" / "turn1.txt"
    assert dumped.is_file() and "[turn 1]" in dumped.read_text()
    assert "[turn 2]" not in dumped.read_text()


def test_image_pool_slots_evict_and_wire(tmp_path):
    """read_image fills pool slots; only pooled images go out as data URIs."""
    from PIL import Image
    store = JobStore(tmp_path / "jobs.db")
    replies = [
        json.dumps({"tool": "read_image",
                    "args": {"path": "a.jpg", "slot": 1, "comment": "band 0"}}),
        json.dumps({"tool": "read_image",
                    "args": {"path": "b.jpg", "slot": 2, "comment": "zoom of band 0"}}),
        json.dumps({"tool": "evict_image", "args": {"slots": [1, 2]}}),
        json.dumps({"final": "pool managed"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = store.create_job(MLJobSpec(prompt="look", model="glimmer-1.5"),
                           owner_id="operator")
    ws = tmp_path / "agents" / job.id / "workspace"
    ws.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg"):
        Image.new("RGB", (8, 8), (200, 180, 140)).save(ws / name)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    # After eviction, the wire copy of the history carries no data URIs.
    wire = runtime._wire_messages(job.id, store.get_ml_context(job.id).messages)
    assert all(not m.images for m in wire)
    # Pool state persisted (both slots free now).
    assert store.get_ml_context(job.id).state["image_pool"] == [None] * 10


def test_image_pool_full_and_slot_conflict(tmp_path):
    from PIL import Image
    store = JobStore(tmp_path / "jobs.db")
    replies = []
    for i in range(11):  # 11th read must fail: pool is 10
        replies.append(json.dumps({"tool": "read_image",
                                   "args": {"path": f"{i}.jpg"}}))
    replies.append(json.dumps({"final": "hit the pool limit"}))
    store, backend, runtime = _runtime(tmp_path, replies)
    job = store.create_job(MLJobSpec(prompt="look", model="glimmer-1.5"),
                           owner_id="operator")
    ws = tmp_path / "agents" / job.id / "workspace"
    ws.mkdir(parents=True)
    for i in range(11):
        Image.new("RGB", (8, 8), (200, 180, 140)).save(ws / f"{i}.jpg")
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(job.id).messages
               if m.name == "read_image"]
    assert "pool is full" in results[-1].content
    assert sum(1 for m in store.get_ml_context(job.id).messages
               if m.name == "read_image" and '"ok": true' in m.content) == 10


def test_read_file_offset_alias_and_truncation_hint(tmp_path):
    replies = [
        json.dumps({"tool": "write_file", "args": {
            "path": "big.txt", "content": "\n".join(f"line {i}" for i in range(2000))}}),
        json.dumps({"tool": "read_file", "args": {"path": "big.txt"}}),
        json.dumps({"tool": "read_file",
                    "args": {"path": "big.txt", "offset": 100}}),
        json.dumps({"final": "paged through it"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(job.id).messages
               if m.name == "read_file"]
    assert len(results) == 2
    first = json.loads(results[0].content)
    assert first["truncated"] is True and first["total_chars"] > 8000
    assert first["next_start_line"] > 0
    second = json.loads(results[1].content)
    assert second["start_line"] == 100 and "line 100" in second["content"]


def test_read_trace_reads_database_only(tmp_path):
    # First job completes with a distinctive action; second reads its trace.
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "first job marker", "progress_pct": 50}}),
        json.dumps({"final": "first done"}),
        json.dumps({"tool": "read_trace",
                    "args": {"job_id": "__TARGET__", "format": "text"}}),
        json.dumps({"final": "reviewed"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    first = _ml_job(store)
    assert runtime.run(first.id).status is JobStatus.SUCCEEDED
    replies[2] = replies[2].replace("__TARGET__", first.id)
    second = _ml_job(store)
    done = runtime.run(second.id)
    assert done.status is JobStatus.SUCCEEDED
    trace_file = tmp_path / "agents" / second.id / "workspace" / "traces" / f"{first.id}.txt"
    assert trace_file.is_file()
    assert "first job marker" in trace_file.read_text()
    results = [m for m in store.get_ml_context(second.id).messages if m.name == "read_trace"]
    assert results and "first done" in results[0].content


def test_read_trace_span_returns_only_the_slice(tmp_path):
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "one", "progress_pct": 10}}),
        json.dumps({"tool": "report_status",
                    "args": {"message": "two", "progress_pct": 50}}),
        json.dumps({"tool": "report_status",
                    "args": {"message": "three", "progress_pct": 90}}),
        json.dumps({"final": "first done"}),
        json.dumps({"tool": "read_trace",
                    "args": {"job_id": "__TARGET__", "format": "text",
                             "start_turn": 2, "end_turn": 3}}),
        json.dumps({"final": "reviewed"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    first = _ml_job(store)
    assert runtime.run(first.id).status is JobStatus.SUCCEEDED
    replies[4] = replies[4].replace("__TARGET__", first.id)
    second = _ml_job(store)
    assert runtime.run(second.id).status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(second.id).messages
               if m.name == "read_trace"]
    assert results
    assert "[turn 2]" in results[0].content and "[turn 3]" in results[0].content
    assert "[turn 1]" not in results[0].content and "[turn 4]" not in results[0].content


def test_runtime_fails_fast_on_repeated_unparseable_replies(tmp_path):
    from orchestrator.agent.runtime import MAX_CONSECUTIVE_PARSE_FAILURES
    replies = ['prose, not JSON'] * (MAX_CONSECUTIVE_PARSE_FAILURES + 2)
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store)
    done = runtime.run(job.id)
    assert done.status is JobStatus.FAILED
    assert "unparseable" in (done.error or "")
    # Only the circuit-breaker count of turns ran, not all canned replies.
    assert len(backend.calls) == MAX_CONSECUTIVE_PARSE_FAILURES
    assert store.get_ml_context(job.id).state["trace"]


def test_ml_job_adopts_running_external_pod_instead_of_creating(tmp_path):
    from orchestrator.cpu_jobs.discover import ExternalPod
    from orchestrator.pods import PodStatus
    from orchestrator.schema import LifetimeMode

    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          discover=lambda: [ExternalPod(
                              instance_id="real-pod-1", name="podctl-glimmer-1.5-720kctx",
                              status="running", shape="gpu:NVIDIA A40",
                              model="glimmer-1.5-720kctx", cost_per_hr=0.59,
                              provider="runpod")])
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    app.store.create_job(MLJobSpec(prompt="answer", model="glimmer-1.5-720kctx"),
                         owner_id="operator")
    app.tick()
    pods = app.store.list_pods()
    assert len(pods) == 1
    assert pods[0].instance_id == "real-pod-1"
    assert pods[0].status is PodStatus.RUNNING
    assert pods[0].lifetime is LifetimeMode.NO_TERMINATE
    job = app.store.list_jobs()[0]
    assert job.pod_key == pods[0].pod_key
    assert job.instance_id == "real-pod-1"
    assert job.status is JobStatus.RUNNING


def test_spawn_ml_job_creates_child_with_parent_linkage(tmp_path):
    replies = [
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"name": "panel-1",
                             "spec": {"prompt": "draw panel 1", "model": "glimmer-1.5",
                                      "max_turns": 5}}}),
        json.dumps({"final": "delegated"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store)
    done = runtime.run(job.id)

    assert done.status is JobStatus.SUCCEEDED
    children = store.children(job.id)
    assert len(children) == 1
    child = children[0]
    assert child.kind is JobKind.ML
    assert child.parent_job_id == job.id
    assert child.name == "panel-1"
    assert child.spec.prompt == "draw panel 1"
    assert child.spec.max_turns == 5


def test_spawn_ml_job_prompt_file(tmp_path):
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "child_prompt.txt",
                             "content": "draw panel 2\ncontinuing the story\n"}}),
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"name": "panel-2",
                             "spec": {"model": "glimmer-1.5", "max_turns": 40},
                             "prompt_file": "child_prompt.txt"}}),
        json.dumps({"final": "delegated"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED

    children = store.children(job.id)
    assert len(children) == 1
    assert children[0].spec.prompt == "draw panel 2\ncontinuing the story\n"
    assert children[0].spec.max_turns == 40


def test_spawn_ml_job_prompt_file_missing_and_conflict(tmp_path):
    replies = [
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"model": "glimmer-1.5"},
                             "prompt_file": "nope.txt"}}),
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"prompt": "inline", "model": "glimmer-1.5"},
                             "prompt_file": "child_prompt.txt"}}),
        json.dumps({"final": "handled"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store)
    runtime.run(job.id)

    assert store.children(job.id) == []
    tool_msgs = [m.content for m in store.get_ml_context(job.id).messages
                 if m.role == "tool" and m.name == "spawn_ml_job"]
    assert "cannot read prompt_file" in tool_msgs[0]
    assert "not both" in tool_msgs[1]


def test_spawn_ml_job_rejects_invalid_spec(tmp_path):
    replies = [
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"prompt": "no model here"}}}),
        json.dumps({"final": "handled"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store)
    runtime.run(job.id)

    assert store.children(job.id) == []
    tool_msgs = [m.content for m in store.get_ml_context(job.id).messages
                 if m.role == "tool" and m.name == "spawn_ml_job"]
    assert "invalid MLJobSpec" in tool_msgs[0]


def test_spawn_ml_job_depth_cap(tmp_path):
    # root (0) -> child (1) -> grandchild (2): the grandchild may not spawn.
    store = JobStore(tmp_path / "jobs.db")
    root = store.create_job(MLJobSpec(prompt="root", model="glimmer-1.5"),
                            owner_id="operator")
    child = store.create_job(MLJobSpec(prompt="child", model="glimmer-1.5"),
                             owner_id="operator", parent_job_id=root.id)
    grandchild = store.create_job(MLJobSpec(prompt="grandchild", model="glimmer-1.5"),
                                  owner_id="operator", parent_job_id=child.id)
    backend = ScriptedBackend([
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"prompt": "too deep", "model": "glimmer-1.5"}}}),
        json.dumps({"final": "stopped"}),
    ])
    runtime = AgentRuntime(
        store, Router(store), backend=backend,
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    runtime.run(grandchild.id)

    assert store.children(grandchild.id) == []
    tool_msgs = [m.content for m in store.get_ml_context(grandchild.id).messages
                 if m.role == "tool" and m.name == "spawn_ml_job"]
    assert "depth cap" in tool_msgs[0]


def test_spawn_ml_job_gated_by_allowed_tools(tmp_path):
    replies = [
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"prompt": "x", "model": "glimmer-1.5"}}}),
        json.dumps({"final": "ok"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store, allowed_tools=("exec", "write_file"))
    runtime.run(job.id)

    assert store.children(job.id) == []
    tool_msgs = [m.content for m in store.get_ml_context(job.id).messages
                 if m.role == "tool" and m.name == "spawn_ml_job"]
    assert "not allowed" in tool_msgs[0]


def test_child_outputs_collected_into_parent_workspace(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    parent = store.create_job(MLJobSpec(prompt="edit", model="glimmer-1.5"),
                              owner_id="operator")
    child = store.create_job(MLJobSpec(prompt="draw panel 1", model="glimmer-1.5"),
                             owner_id="operator", parent_job_id=parent.id)
    backend = ScriptedBackend([
        json.dumps({"tool": "write_file",
                    "args": {"path": "panel.svg",
                             "content": "<svg viewBox=\"0 0 800 600\"></svg>\n"}}),
        json.dumps({"final": "panel drawn"}),
    ])
    runtime = AgentRuntime(
        store, Router(store), backend=backend,
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    runtime.run(child.id)

    collected = tmp_path / "agents" / parent.id / "workspace" / "children" / child.id / "panel.svg"
    assert collected.read_text() == '<svg viewBox="0 0 800 600"></svg>\n'


def test_extract_json_tolerates_literal_newlines_in_strings():
    # Models write multi-line file contents with real line breaks in the
    # JSON string; strict parsing discarded the whole turn for that.
    from orchestrator.agent.runtime import _extract_json
    action = _extract_json('{"tool": "write_file", "args": {"path": "x.txt", '
                           '"content": "line one\nline two\n"}}')
    assert action["tool"] == "write_file"
    assert action["args"]["content"] == "line one\nline two\n"


def test_job_status_wait_s_blocks_and_reports(tmp_path):
    store, backend, runtime = _runtime(tmp_path, [
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"prompt": "child", "model": "glimmer-1.5"}}}),
        json.dumps({"final": "ok"}),
    ])
    job = _ml_job(store)
    runtime.run(job.id)
    child = store.children(job.id)[0]

    # A second runtime against the same store waits on the child.
    runtime2 = AgentRuntime(
        store, Router(store),
        backend=ScriptedBackend([
            json.dumps({"tool": "job_status",
                        "args": {"job_id": child.id, "wait_s": 0.2}}),
            json.dumps({"final": "checked"}),
        ]),
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents")
    started = time.monotonic()
    runtime2.run(store.reopen(job.id).id)
    assert time.monotonic() - started >= 0.2
    tool_msgs = [m.content for m in store.get_ml_context(job.id).messages
                 if m.role == "tool" and m.name == "job_status"]
    assert json.loads(tool_msgs[-1])["waited_s"] == 0.2


def test_default_prompt_documents_spawn_ml_job():
    from orchestrator.agent.runtime import DEFAULT_SYSTEM_PROMPT
    assert "spawn_ml_job" in DEFAULT_SYSTEM_PROMPT
    assert "children/<job_id>" in DEFAULT_SYSTEM_PROMPT


def test_scheduler_without_runtime_leaves_ml_jobs_running(tmp_path):
    from orchestrator.cpu_jobs.discover import ExternalPod
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend(),
                          discover=lambda: [ExternalPod(
                              instance_id="real-1", name="podctl-glimmer-1.5",
                              status="running", shape="gpu:NVIDIA A40",
                              model="glimmer-1.5", cost_per_hr=0.59, provider="runpod")])
    app.set_scheduler_running(True)
    app.set_auto_pod_creation(True)
    app.store.create_job(MLJobSpec(prompt="answer", model="glimmer-1.5"), owner_id="operator")
    app.tick()
    assert app.store.list_jobs()[0].status is JobStatus.RUNNING


# ------------------------------------------------------- loop detection --
def test_detect_loop_flags_repeated_phrase():
    from orchestrator.agent.runtime import _detect_loop
    assert _detect_loop('{"tool": "report_status", "args": {"message": "ok"}}') is None
    loop = _detect_loop("the word błyszczą błyszczą błyszczą błyszczą błyszczą")
    assert loop and loop["unit"] == "błyszczą" and loop["count"] >= 4
    loop = _detect_loop("I cannot tell whether it is masła masła masła masła")
    assert loop and loop["count"] == 4
    # Two repeats are not a loop.
    assert _detect_loop("masła masła is fine here") is None


def test_runtime_intervenes_on_looping_reply(tmp_path):
    replies = [
        "błyszczą błyszczą błyszczą błyszczą błyszczą błyszczą",
        json.dumps({"tool": "report_status", "args": {"message": "recovered"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    ctx = store.get_ml_context(done.id)
    assert any("loop detected" in m.content for m in ctx.messages)
    assert any(m.name == "loop" for m in ctx.messages)
    # The raw looping reply is in the trace, not in history.
    assert "błyszczą" in ctx.state["trace"][0]["reply"]


def test_runtime_fails_after_repeated_loops(tmp_path):
    from orchestrator.agent.runtime import MAX_CONSECUTIVE_LOOPS
    replies = ["word word word word word"] * MAX_CONSECUTIVE_LOOPS
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.FAILED
    assert "looping replies" in (done.error or "")


def test_detect_fuzzy_loop_flags_numbered_enumeration_spiral():
    from orchestrator.agent.runtime import _detect_fuzzy_loop
    spiral = "\n".join(
        f'{n}. Line {n}: "1 łyżeczka mąki wrocławskej" — s21: '
        f'"1 łyżeczka mąki wrocławskej" — yes.' for n in range(167, 173))
    loop = _detect_fuzzy_loop(spiral)
    assert loop and loop["fuzzy"] is True and loop["count"] == 6
    # Three near-duplicates are below threshold.
    assert _detect_fuzzy_loop("\n".join(spiral.splitlines()[:3])) is None
    # A genuine numbered list differs in content, not just counters.
    assert _detect_fuzzy_loop(
        "1. mąki\n2. cukru\n3. jajka\n4. mleka") is None
    # Single-line prose is the verbatim detector's job, not fuzzy's.
    assert _detect_fuzzy_loop("one long line with no breaks") is None
    # Case / quote differences alone still normalize away.
    assert _detect_fuzzy_loop(
        '1. "MĄKI" wrocławska\n2. mąki wrocławska\n3. Mąki wrocławska\n'
        '4. mąki wrocławska') is not None


def test_runtime_intervenes_on_fuzzy_enumeration_loop(tmp_path):
    spiral = "\n".join(
        f'{n}. Line {n}: "1 łyżeczka mąki wrocławskej" — s21: '
        f'"1 łyżeczka mąki wrocławskej" — yes.' for n in range(160, 168))
    replies = [
        spiral,
        json.dumps({"tool": "report_status", "args": {"message": "recovered"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    ctx = store.get_ml_context(done.id)
    assert any("near-duplicate lines" in m.content for m in ctx.messages)
    assert any(m.name == "loop" for m in ctx.messages)
    # The spiralling reply is in the trace only, never executed.
    assert "160. Line 160" in ctx.state["trace"][0]["reply"]


def test_runtime_refuses_identical_call_streak(tmp_path):
    call = json.dumps({"tool": "report_status",
                       "args": {"message": "same", "progress_pct": 10}})
    replies = [call, call, call,
               json.dumps({"tool": "report_status",
                           "args": {"message": "different"}}),
               json.dumps({"final": "done"})]
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "report_status"]
    assert len(results) == 4  # third identical call refused, not executed
    assert "exact call 3 times" in results[2].content


def test_build_system_prompt_filters_tools():
    from orchestrator.agent.runtime import build_system_prompt
    text = build_system_prompt(("read_file", "write_file"))
    assert "read_file" in text and "write_file" in text
    assert "exec" not in text and "spawn_ml_job" not in text and "crop" not in text
    # Aliases resolve to canonical names.
    text = build_system_prompt(("cpu_job",))
    assert "spawn_cpu_job" in text
    # Attachment cap renumbers the pool docs.
    text = build_system_prompt(("read_image",), max_trajectory_attachments=4)
    assert "4-slot" in text and "1-4" in text and "a 5th image" in text


def test_max_trajectory_attachments_caps_pool(tmp_path):
    replies = []
    for i in range(3):
        replies.append(json.dumps({"tool": "write_file",
                                   "args": {"path": f"img{i}.jpg",
                                            "content": "not really a jpeg"}}))
    replies += [
        json.dumps({"tool": "read_image", "args": {"path": "img0.jpg"}}),
        json.dumps({"tool": "read_image", "args": {"path": "img1.jpg"}}),
        json.dumps({"tool": "read_image", "args": {"path": "img2.jpg"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = _ml_job(store, allowed_tools=("write_file", "read_image"),
                  max_trajectory_attachments=2)
    done = runtime.run(job.id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "read_image"]
    assert "trajectory attachment cap" in results[2].content


def test_read_image_reread_warning(tmp_path):
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "band.jpg", "content": "x"}}),
        json.dumps({"tool": "read_image", "args": {"path": "band.jpg"}}),
        json.dumps({"tool": "read_image", "args": {"path": "band.jpg"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "read_image"]
    assert "warning" not in results[0].content
    assert "duplicate view" in results[1].content


def test_read_image_occupied_slot_relocates_to_free_slot(tmp_path):
    """Naming an occupied slot with a free slot elsewhere relocates
    instead of erroring, and the result reports the swap."""
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "a.jpg", "content": "fake"}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "b.jpg", "content": "fake"}}),
        json.dumps({"tool": "read_image",
                    "args": {"path": "a.jpg", "slot": 1, "comment": "first"}}),
        json.dumps({"tool": "read_image",
                    "args": {"path": "b.jpg", "slot": 1, "comment": "second"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "read_image"]
    assert '"slot": 1' in results[0].content
    assert "relocated" in results[1].content
    assert '"requested_slot": 1' in results[1].content
    assert '"occupied_by": "a.jpg"' in results[1].content
    assert '"slot": 2' in results[1].content
    pool = store.get_ml_context(done.id).state["image_pool"]
    assert pool[0]["path"] == "a.jpg" and pool[1]["path"] == "b.jpg"


def test_read_image_batch_places_all_in_one_call(tmp_path):
    """{"paths": [...]} loads several images in one turn, in order."""
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "a.jpg", "content": "fake"}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "b.jpg", "content": "fake"}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "c.jpg", "content": "fake"}}),
        json.dumps({"tool": "read_image", "args": {"paths": [
            {"path": "a.jpg", "slot": 1, "comment": "first"},
            "b.jpg",
            {"path": "c.jpg", "slot": 3, "comment": "third"},
        ]}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "read_image"]
    assert len(results) == 1  # one tool result for the whole batch
    assert '"placed": 3' in results[0].content
    assert '"slot": 1' in results[0].content
    assert '"slot": 2' in results[0].content  # b.jpg took the first free slot
    assert '"slot": 3' in results[0].content
    pool = store.get_ml_context(done.id).state["image_pool"]
    assert [e["path"] if e else None for e in pool[:3]] == ["a.jpg", "b.jpg", "c.jpg"]
    # Each image landed as its own user message for the next turn.
    user_images = [m for m in store.get_ml_context(done.id).messages
                   if m.role == "user" and m.images]
    assert len(user_images) == 3


def test_read_image_batch_partial_failure_and_relocation(tmp_path):
    """A missing file fails only its entry; an occupied slot relocates."""
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "a.jpg", "content": "fake"}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "b.jpg", "content": "fake"}}),
        json.dumps({"tool": "read_image", "args": {"path": "a.jpg", "slot": 1}}),
        json.dumps({"tool": "read_image", "args": {"paths": [
            {"path": "b.jpg", "slot": 1},      # occupied by a.jpg -> relocate
            {"path": "missing.jpg"},            # no such file
        ]}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "read_image"]
    batch = results[1].content
    assert '"relocated"' in batch and '"requested_slot": 1' in batch
    assert '"slot": 2' in batch
    assert "no such file: missing.jpg" in batch
    assert '"placed": 1' in batch
    pool = store.get_ml_context(done.id).state["image_pool"]
    assert pool[0]["path"] == "a.jpg" and pool[1]["path"] == "b.jpg"


def test_find_uncertain_lists_uncertain_words(tmp_path):
    data = {"recipes": [{"sections": [{"heading": "Składniki", "lines": [
        {"words": [{"text": "mąki", "status": "certain"},
                   {"text": "masła", "status": "uncertain",
                    "candidates": ["masła", "mleka", "mąki"]},
                   {"text": "?", "status": "gave_up"}]}]}]}]}
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "t.json", "content": json.dumps(data)}}),
        json.dumps({"tool": "find_uncertain", "args": {"path": "t.json"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    done = runtime.run(_ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    result = [m for m in store.get_ml_context(done.id).messages
              if m.name == "find_uncertain"][0]
    assert '"text": "masła"' in result.content
    assert '"uncertain": 1' in result.content and '"gave_up": 1' in result.content


def test_validate_read_back_gate(tmp_path):
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "t.json", "content": '{"recipes": []}'}}),
        json.dumps({"tool": "validate", "args": {"path": "t.json"}}),
        json.dumps({"tool": "read_file", "args": {"path": "t.json"}}),
        json.dumps({"tool": "validate", "args": {"path": "t.json"}}),
        json.dumps({"final": "done"}),
    ]
    # validate needs a staged toolkit; use the prepare hook.
    from orchestrator.cookbook.staging import prepare_hook, stage_state
    store, backend, runtime = _runtime(tmp_path, replies, prepare=prepare_hook)
    job = store.create_job(
        MLJobSpec(prompt="check", model="glimmer-1.5",
                  context=MLContext(state={"cookbook": stage_state(
                      stage="validate", stem="synth", scan=Path("synth.png"))})),
        owner_id="operator")
    done = runtime.run(job.id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "validate"]
    assert "read-back gate" in results[0].content
    assert "missing/empty 'recipes'" in results[1].content


def test_scheduler_ml_in_flight_cap(tmp_path):
    # With the default cap of 1, a second RUNNING ML job is not started
    # while the first worker is still registered.
    app = OrchestratorApp(JobStore(tmp_path / "jobs.db"), backend=DryRunBackend())
    app._ml_workers.add("first")
    app.agent_runtime = object()  # non-None: _start_ml_jobs proceeds
    app.store.create_job(MLJobSpec(prompt="a", model="glimmer-1.5"), owner_id="o")
    app.store.create_job(MLJobSpec(prompt="b", model="glimmer-1.5"), owner_id="o")
    for job in app.store.list_jobs():
        app.store.update_status(job.id, JobStatus.PROVISIONING)
        app.store.update_status(job.id, JobStatus.RUNNING)
    app._start_ml_jobs()
    assert len(app._ml_workers) == 1  # cap held; nothing new started
    app.set_max_in_flight_ml(2)
    assert app.max_in_flight_ml() == 2

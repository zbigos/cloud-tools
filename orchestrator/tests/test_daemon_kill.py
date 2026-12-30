"""The real daemon, killed at bad moments and started again."""

import json
import os
import signal
import socket
import subprocess
import threading
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from daemon_process import Daemon, wait_until

from orchestrator import JobStatus, MLJobSpec, sandbox_available
from orchestrator.daemon import InstanceLock

HOLDS = {JobStatus.ALLOCATING: "creating", JobStatus.PROVISIONING: "created", JobStatus.RUNNING: "running",
         JobStatus.COLLECTING: "downloading", JobStatus.DESTROYING: "destroying"}


@pytest.fixture
def daemon(tmp_path: Path) -> Iterator[Daemon]:
    daemon = Daemon(tmp_path)
    yield daemon
    if daemon.process and daemon.process.poll() is None:
        daemon.kill()


@pytest.mark.parametrize("ends", ["while it is down", "after it is back"])
@pytest.mark.parametrize("state", list(HOLDS))
def test_killed_during_a_cpu_job(daemon: Daemon, state: JobStatus, ends: str) -> None:
    daemon.podctl.hold(HOLDS[state])
    job = daemon.job()
    daemon.start()
    wait_until(lambda: daemon.status(job) is state and HOLDS[state] in [e["event"] for e in _events(daemon, job.id)])
    assert daemon.kill() == -signal.SIGKILL
    if ends == "while it is down":
        daemon.podctl.release(HOLDS[state])
        wait_until(lambda: daemon.podctl.destroyed)
    daemon.start()
    if ends == "after it is back":
        info = daemon.info()
        assert info and info["reattached"] == 1
        wait_until(daemon.ticked)
        assert daemon.status(job) is state
        daemon.podctl.release(HOLDS[state])
    wait_until(daemon.settled)
    assert daemon.status(job) is JobStatus.SUCCEEDED
    assert daemon.podctl.created == [f"orch-{job.id[:12]}-1"] and daemon.podctl.destroyed == ["pod0"]


def test_restart_loads_a_new_process_and_leaves_jobs_alone(daemon: Daemon) -> None:
    daemon.podctl.hold("running")
    job = daemon.job()
    daemon.start()
    wait_until(lambda: daemon.status(job) is JobStatus.RUNNING)
    before = daemon.info()
    result = daemon.cloudctl("restart")
    assert result.returncode == 0 and "1 running CPU job(s) reattached" in result.stdout, result
    after = daemon.info()
    assert before and after and after["pid"] == before["pid"] and after["started_at"] > before["started_at"]
    assert daemon.process and daemon.process.poll() is None

    # Nothing leaked across: the old port is closed, and podctl holds no socket and no daemon lock.
    port = int(before["url"].rsplit(":", 1)[1])
    if after["url"] != before["url"]:
        with socket.socket() as s:
            assert s.connect_ex(("127.0.0.1", port)) != 0
    podctl = next(e for e in _events(daemon, job.id) if e["event"] == "started")["pid"]
    held = [os.readlink(f"/proc/{podctl}/fd/{fd}") for fd in os.listdir(f"/proc/{podctl}/fd")]
    assert not [f for f in held if f.startswith("socket:") or "jobs.db" in f]
    assert [f for f in held if f.endswith("/lock")]

    daemon.podctl.release("running")
    wait_until(daemon.settled)
    assert daemon.status(job) is JobStatus.SUCCEEDED and len(daemon.podctl.created) == 1
    wait_until(lambda: not Path(f"/proc/{podctl}").exists())  # reaped, although an earlier image started it


def _events(daemon: Daemon, job_id: str) -> list[dict[str, object]]:
    path = daemon.store.path.parent / "runs" / job_id / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_sigterm_exits_at_once_and_leaves_the_run(daemon: Daemon) -> None:
    daemon.podctl.hold("running")
    job = daemon.job()
    daemon.start()
    wait_until(lambda: daemon.status(job) is JobStatus.RUNNING)
    assert daemon.kill(signal.SIGTERM) == 0
    assert daemon.status(job) is JobStatus.RUNNING and len(daemon.podctl.pods()) == 1
    assert daemon.cloudctl("restart").returncode == 1  # nothing to restart
    daemon.start()
    daemon.podctl.release("running")
    wait_until(daemon.settled)
    assert len(daemon.podctl.created) == 1


def test_the_first_start_ever_creates_the_data_folder(tmp_path: Path) -> None:
    with InstanceLock(tmp_path / "share" / "orchestrator" / "jobs.db") as lock:
        assert lock.path.is_file()


def test_a_second_daemon_on_the_same_database_refuses(daemon: Daemon) -> None:
    daemon.start()
    first = daemon.process
    with daemon.log.open("ab") as log:
        result = subprocess.run(daemon.command(), stdout=log, stderr=log, env=daemon.env(), timeout=20)
    assert result.returncode == 1 and first and first.poll() is None
    assert f"another orchestrator (pid {first.pid}) is already using" in daemon.log.read_text()


@pytest.mark.skipif(not sandbox_available(), reason="needs bwrap")
@pytest.mark.parametrize("during", ["model call", "tool call"])
def test_killed_in_the_middle_of_an_agents_turn(tmp_path: Path, during: str) -> None:
    seen: list[list[dict[str, str]]] = []
    asked, answer = threading.Event(), threading.Event()
    if during == "tool call":
        answer.set()

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
            seen.append(messages)
            asked.set()
            answer.wait(20)
            if len(seen) <= 1:
                reply = json.dumps({"tool": "exec", "args": {"command": "echo x >> log; sleep 30"}})
            else:
                reply = '{"final": "done"}'
            body = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # the daemon that asked is gone

    model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=model.serve_forever, args=(0.01,), daemon=True).start()
    daemon = Daemon(tmp_path, "--agent-http", f"http://127.0.0.1:{model.server_port}")
    pod = {"id": "gpu1", "name": "m", "status": "running", "shape": "gpu:X", "provider": "runpod"}
    (daemon.podctl.dir / "pods.json").write_text(json.dumps({"gpu1": pod}))
    (tmp_path / ".cache" / "podctl").mkdir(parents=True)
    (tmp_path / ".cache" / "podctl" / "serve.json").write_text('{"gpu1": {"model": "glimmer-1.5"}}')
    job = daemon.store.create_job(MLJobSpec(prompt="p", model="glimmer-1.5"), owner_id="o")
    log = tmp_path / "agents" / job.id / "workspace" / "log"
    try:
        daemon.start()
        assert asked.wait(20)
        if during == "tool call":
            wait_until(log.exists)
        daemon.kill()
        answer.set()
        daemon.start()
        wait_until(lambda: daemon.status(job) is JobStatus.SUCCEEDED)
        assert len(seen) == 2
        last = seen[-1][-1]
        if during == "tool call":
            assert "interrupted" in last["content"] and log.read_text() == "x\n"  # not run again
        else:
            assert seen[1] == seen[0]  # the same question once more
        url = (daemon.info() or {"url": ""})["url"]
        page = json.loads(urllib.request.urlopen(f"{url}/api/job/{job.id}", timeout=5).read())
        assert [t["turn"] for t in page["context"]["state"]["trace"]] == ([1, 2] if during == "tool call" else [1])
    finally:
        if daemon.process and daemon.process.poll() is None:
            daemon.kill()
        model.shutdown()
        model.server_close()

"""The web UI refuses requests from other sites, and chat targets outside its own folder."""

import http.client
import json
import threading
import urllib.parse
from collections.abc import Iterator
from pathlib import Path

import pytest

from orchestrator import JobStore
from orchestrator.notifications import Channel, Event
from orchestrator.server import OrchestratorApp, make_server
from orchestrator.web.handler import WebServer

CPU_FORM = {"shape": "s", "image": "i", "command": "c"}

UI = tuple[OrchestratorApp, WebServer]


@pytest.fixture
def ui(tmp_path: Path) -> Iterator[UI]:
    app = OrchestratorApp(JobStore(tmp_path / "db" / "jobs.db"), discover=lambda: [])
    server = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield app, server
    server.stop_ticking.set()
    server.shutdown()
    server.server_close()


def _request(server: WebServer, method: str, path: str, form: dict[str, str] | None = None,
             host: str | None = "127.0.0.1:{port}",
             headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    """Send exactly these headers. ``{port}`` stands for the server's port."""
    port = server.server_port
    body = urllib.parse.urlencode(form or {}).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Content-Length", str(len(body)))
        for name, value in {"Host": host, **(headers or {})}.items():
            if value is not None:
                conn.putheader(name, value.format(port=port))
        conn.endheaders(body)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


@pytest.mark.parametrize("host", ["127.0.0.1:{port}", "localhost:{port}", "LOCALHOST",
                                  "[::1]:{port}", "localhost:9999"])
def test_local_hosts_are_served(ui: UI, host: str) -> None:
    assert _request(ui[1], "GET", "/api/state", host=host)[0] == 200


@pytest.mark.parametrize("host", ["evil.example", "evil.example:{port}", "127.0.0.1.evil.example",
                                  "localhost@evil.example", "10.0.0.1", "localhost:x", "", None])
@pytest.mark.parametrize("method", ["GET", "POST"])
def test_other_hosts_are_refused(ui: UI, method: str, host: str | None) -> None:
    app, server = ui
    path = "/api/state" if method == "GET" else "/action/new-cpu-job"
    status, body = _request(server, method, path, CPU_FORM, host=host)
    assert status == 403 and b"scheduler_running" not in body
    assert app.store.list_jobs() == []


def test_configured_bind_host_is_served(ui: UI) -> None:
    ui[1].bind_host = "mybox.lan"
    assert _request(ui[1], "GET", "/", host="mybox.lan:{port}")[0] == 200


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"}, {"Origin": "null"},
    {"Origin": "http://127.0.0.1:1"}, {"Origin": "http://localhost:{port}"},
    {"Sec-Fetch-Site": "cross-site"}])
def test_cross_origin_posts_are_refused(ui: UI, headers: dict[str, str]) -> None:
    app, server = ui
    assert _request(server, "POST", "/action/new-cpu-job", CPU_FORM, headers=headers)[0] == 403
    assert app.store.list_jobs() == []


@pytest.mark.parametrize("headers", [
    {}, {"Origin": "http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"}])
def test_own_forms_and_curl_still_work(ui: UI, headers: dict[str, str]) -> None:
    app, server = ui
    assert _request(server, "POST", "/action/new-cpu-job", CPU_FORM, headers=headers)[0] == 303
    assert len(app.store.list_jobs()) == 1


def test_a_link_from_another_site_may_open_the_page(ui: UI) -> None:
    assert _request(ui[1], "GET", "/", headers={"Sec-Fetch-Site": "cross-site"})[0] == 200


# -- chat subscribers ---------------------------------------------------------

def _add_chat(server: WebServer, target: str) -> int:
    return _request(server, "POST", "/action/add-subscriber",
                    {"name": "n", "channel": "chat", "target": target})[0]


def test_chat_target_is_a_file_in_the_chat_directory(ui: UI, tmp_path: Path) -> None:
    app, server = ui
    assert _add_chat(server, "ops.jsonl") == 303
    app.router.emit(Event.JOB_QUEUED, "hello")
    line = (tmp_path / "db" / "chat" / "ops.jsonl").read_text()
    assert json.loads(line)["message"] == "hello"


@pytest.mark.parametrize("target", ["{tmp}/x", "../x", "a/../../x", ".", "", "link/x"])
def test_chat_target_elsewhere_is_refused(ui: UI, tmp_path: Path, target: str) -> None:
    app, server = ui
    (tmp_path / "db" / "chat").mkdir()
    (tmp_path / "db" / "chat" / "link").symlink_to(tmp_path)
    assert _add_chat(server, target.format(tmp=tmp_path)) == 400
    assert app.router.subscribers() == []


def test_stored_subscribers_keep_their_target(ui: UI, tmp_path: Path) -> None:
    app, _ = ui
    app.router.add_subscriber(name="old", channel=Channel.CHAT, target=str(tmp_path / "old.jsonl"))
    app.router.emit(Event.JOB_QUEUED, "hello")
    assert (tmp_path / "old.jsonl").exists()

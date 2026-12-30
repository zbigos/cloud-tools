"""Pages follow the daemon without reloading: the event stream, and what ``live.js`` relies on."""

import http.client
import re
import shutil
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from web_client import req

from orchestrator import CPUJobSpec, JobStore, MLJobSpec
from orchestrator.server import OrchestratorApp
from orchestrator.web.live import CHANGE, RETRY, change_events
from orchestrator.web.render import load

Client = tuple[OrchestratorApp, int]


@contextmanager
def stream(port: int, host: str = "127.0.0.1") -> Iterator[http.client.HTTPResponse]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/api/events", headers={"Host": host})
    try:
        yield conn.getresponse()
    finally:
        conn.close()


def next_event(response: http.client.HTTPResponse) -> bytes:
    return response.readline() + response.readline()


def test_an_event_follows_every_change(client: Client) -> None:
    app, port = client
    with stream(port) as response:
        assert response.getheader("Content-Type") == "text/event-stream"
        assert [next_event(response), next_event(response)] == [RETRY, CHANGE]
        cloudctl = JobStore(app.store.path)  # another connection, like another process
        cloudctl.create_job(CPUJobSpec(shape="s", image="i", command="c"), owner_id="o")
        assert next_event(response) == CHANGE


def test_events_without_a_change_are_rare(tmp_path: Path) -> None:
    """Every 10 s in real life, so that ages move on and a dead scheduler shows."""
    stop = threading.Event()
    events = change_events(JobStore(tmp_path / "jobs.db"), stop, poll_s=0.001, quiet_s=0.05)
    assert [next(events) for _ in range(3)] == [RETRY, CHANGE, CHANGE]
    stop.set()
    assert list(events) == []


def test_other_sites_get_no_events(client: Client) -> None:
    with stream(client[1], host="evil.example") as response:
        assert response.status == 403


def test_every_page_is_live(client: Client) -> None:
    app, port = client
    job = app.store.create_job(MLJobSpec(prompt="p", model="m"), owner_id="o")
    for path in ("/", "/archive", "/notifications", f"/job/{job.id}"):
        page = req(port, "GET", path)[1].decode()
        assert '<script src="/live.js"' in page and 'id="offline"' in page and "location.reload" not in page
        regions = re.findall(r"<[^>]* data-live[^>]*>", page)
        ids = [re.search(r'\bid="([\w-]+)"', tag) for tag in regions]
        assert regions and all(ids) and len({m[1] for m in ids if m}) == len(regions)
    assert f'<tr data-key="{job.id}">' in req(port, "GET", "/")[1].decode()
    assert b"EventSource" in req(port, "GET", "/live.js")[1]


CHECKS = """
const page = (rows) => {
  const box = document.createElement("div");
  box.innerHTML = `<table><tr><th>Job</th></tr>${rows}</table>`;
  return box;
};
const row = (id, status) => `<tr data-key="${id}"><td>${status}</td><td><form><input type="hidden"
  value="${id}"><input class="typed" value="5"><button>Cancel</button></form></td></tr>\\n`;
const none = "<tr><td>Nothing pending.</td></tr>";
const same = (box, rows) => box.innerHTML.replace(/\\s+/g, "") === page(rows).innerHTML.replace(/\\s+/g, "");
const failed = [];
const check = (what, ok) => ok || failed.push(what);

const box = page(row("a", "queued") + row("b", "queued"));
const b = box.querySelector("[data-key=b]");
b.querySelector(".typed").value = "typed by hand";
const text = b.querySelector("td").firstChild;
const steps = {
  "a row comes first": row("n", "new") + row("a", "queued") + row("b", "queued"),
  "rows leave": row("b", "queued"),
  "a status changes": row("b", "running"),
  "a row comes last": row("b", "running") + row("c", "x"),
};
for (const [what, rows] of Object.entries(steps)) {
  morph(box, page(rows));
  check(what, same(box, rows));
  check(what + ": the row is the same one", box.querySelector("[data-key=b]") === b);
}
check("typed text stays", b.querySelector(".typed").value === "typed by hand");
check("only the text changed", b.querySelector("td").firstChild === text && text.data === "running");
for (const rows of [none, row("a", "queued"), none, row("c", "x") + row("a", "y"), row("a", "y") + row("c", "x")]) {
  morph(box, page(rows));
  check("rows and the empty row take turns", same(box, rows));
}
document.body.textContent = failed.length ? "FAILED: " + failed.join("; ") : "all good";
"""


@pytest.mark.skipif(not (CHROME := shutil.which("google-chrome") or shutil.which("chromium")),
                    reason="needs Chrome")
def test_morph_in_a_real_browser(tmp_path: Path) -> None:
    """Rows keep their identity, or a click on Cancel could hit another job's button."""
    page = tmp_path / "checks.html"
    page.write_text(f"<!doctype html><body><script>{load('live.js')}</script><script>{CHECKS}</script></body>")
    shown = subprocess.run([str(CHROME), "--headless", "--no-sandbox", "--disable-background-networking", "--dump-dom",
                            f"--user-data-dir={tmp_path / 'profile'}", page.as_uri()],
                           capture_output=True, text=True, timeout=60)
    assert "<body>all good" in shown.stdout, shown.stdout[-500:] + shown.stderr[-500:]

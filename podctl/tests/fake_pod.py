"""A pretend model pod for the tunnel and `model claude` tests: a stub model
server, plus fake `ssh` and `claude` commands to put on PATH."""

from __future__ import annotations

import http.server
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Forwards -L to FAKE_POD_PORT. Any other command is the boot-phase question.
SSH = """#!{python} -IS
import os, socket, sys, threading
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"] + "/ssh.log", "a") as f:
    f.write(" ".join(args) + "\\n")
if "-L" not in args:
    print(os.environ.get("FAKE_PHASE", "ready"))
    sys.exit(0)
listen = int(args[args.index("-L") + 1].split(":")[1])
def pump(a, b):
    try:
        while data := a.recv(65536):
            b.sendall(data)
    except OSError:
        pass
    for s in (a, b):
        try: s.shutdown(socket.SHUT_RDWR)
        except OSError: pass
server = socket.create_server(("127.0.0.1", listen))
while True:
    client, _ = server.accept()
    try:
        pod = socket.create_connection(("127.0.0.1", int(os.environ["FAKE_POD_PORT"])))
    except OSError:
        client.close()
        continue
    for pair in ((client, pod), (pod, client)):
        threading.Thread(target=pump, args=pair, daemon=True).start()
"""

# Dumps what it was given, then does what FAKE_CLAUDE says.
CLAUDE = """#!{python} -IS
import json, os, signal, stat, sys, time
log = os.environ["FAKE_LOG"]
path = sys.argv[sys.argv.index("--settings") + 1]
got = {"argv": sys.argv[1:], "env": dict(os.environ), "settings": json.load(open(path)), "settings_path": path,
       "mode": stat.S_IMODE(os.stat(path).st_mode), "pid": os.getpid(),
       "sigint_ignored": signal.getsignal(signal.SIGINT) == signal.SIG_IGN}
mode = os.environ.get("FAKE_CLAUDE", "exit 0")
if mode == "wait":
    signal.signal(signal.SIGINT, lambda *_: open(log + "/sigint", "w").close())
else:
    got["stdin"] = sys.stdin.read()
with open(log + "/claude.tmp", "w") as f:
    json.dump(got, f)
os.rename(log + "/claude.tmp", log + "/claude.json")
if mode == "wait":
    while not os.path.exists(log + "/quit"):
        time.sleep(0.02)
    sys.exit(7)
if mode == "killed":
    os.kill(os.getpid(), signal.SIGKILL)
sys.exit(int(mode.split()[1]))
"""


@dataclass
class Stub:
    """What the model server says, and what it was asked."""
    models: dict[str, Any] = field(default_factory=lambda: {"id": "stub-model"})
    props: dict[str, Any] = field(default_factory=lambda: {"default_generation_settings": {"n_ctx": 131072}})
    api_key: str | None = None
    messages_status: int = 200
    port: int = 0
    requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


@contextmanager
def model_server(stub: Stub) -> Iterator[Stub]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:
            pass

        def reply(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def answer(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            stub.requests.append((self.path, body))
            if stub.api_key and self.headers.get("Authorization") != f"Bearer {stub.api_key}":
                self.reply(401, {"error": "bad key"})
            elif self.path == "/v1/models":
                self.reply(200, {"data": [stub.models]})
            elif self.path == "/props":
                self.reply(200, stub.props)
            elif self.path == "/v1/messages":
                self.reply(stub.messages_status, {"content": [], "usage": {"input_tokens": 3, "output_tokens": 1}})
            else:
                self.reply(404, {"error": "not found"})

        do_GET = do_POST = answer

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    stub.port = server.server_address[1]
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield stub
    finally:
        server.shutdown()
        server.server_close()


def write_command(folder: Path, name: str, source: str) -> Path:
    path = folder / name
    path.write_text(source.replace("{python}", sys.executable))
    path.chmod(0o755)
    return path


def write_config(folder: Path, *, ssh_port: int = 1, ssh_key: Path | None = None) -> Path:
    """Fake-provider config whose pods all live on 127.0.0.1."""
    key = ssh_key or folder / "id"
    if ssh_key is None:
        Path(f"{key}.pub").write_text("ssh-ed25519 AAAA test")
    config = folder / "config.toml"
    config.write_text(f'default_provider = "fake"\n[providers.fake]\nstate_file = "{folder}/pods.json"\n'
                      f'ssh_private_key = "{key}"\nssh_host = "127.0.0.1"\nssh_port = {ssh_port}\n')
    return config


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")  # an orphan nobody has reaped yet is dead too
    return not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"


def wait_until(condition: Callable[[], object], timeout: float = 15) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)

"""The scripts that run on pods: the real boot script run locally with fake `hf`,
`vllm` and `llama-server` binaries, and a syntax check of all of them."""

import functools
import http.server
import os
import shutil
import socket
import subprocess
import threading
import time
from importlib import resources
from pathlib import Path

import pytest

from podctl.pod_scripts import ssh_bootstrap_cmd
from podctl.serving.pod_spec import serve_script


def test_script_syntax() -> None:
    subprocess.run(["bash", "-n", "-c", serve_script()], check=True)
    cmd = ssh_bootstrap_cmd()
    subprocess.run(["bash", "-n", "-c", cmd[2]], check=True)
    assert cmd[2].rstrip().endswith("exec sleep infinity")
    assert "exec sleep infinity" not in serve_script().split("\n", 1)[0]  # bootstrap must return


@pytest.mark.skipif(not shutil.which("shellcheck"), reason="shellcheck not installed")
def test_scripts_shellcheck() -> None:
    d = resources.files("podctl").joinpath("scripts")
    subprocess.run(["shellcheck", "-s", "bash", *(str(f) for f in d.iterdir() if f.name.endswith(".sh"))],
                   check=True)


FAKE_HF = """#!/bin/bash
# fake `hf download REPO --local-dir DIR`
echo "fake hf $@"; echo hf >> "$CALLS"
dir=""; while [ $# -gt 0 ]; do [ "$1" = --local-dir ] && dir="$2"; shift; done
mkdir -p "$dir" && echo weights > "$dir/model.safetensors"
"""
FAKE_VLLM = """#!/usr/bin/env python3
import sys, os, http.server
# also stands in for llama-server: both get --port and serve /health
open(os.environ["CALLS"], "a").write(os.path.basename(sys.argv[0]) + " " + " ".join(sys.argv[1:]) + "\\n")
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def run_boot(tmp_path: Path, port: int, **extra_env: str) -> str:
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    (bin_ / "hf").write_text(FAKE_HF)
    (bin_ / "vllm").write_text(FAKE_VLLM)
    os.chmod(bin_ / "hf", 0o755)
    os.chmod(bin_ / "vllm", 0o755)
    (bin_ / "llama-server").write_text(FAKE_VLLM)
    os.chmod(bin_ / "llama-server", 0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "CALLS": str(tmp_path / "calls"),
           "PODCTL_SKIP_SSHD": "1", "PODCTL_HEALTH_INTERVAL": "0.05", "PODCTL_LOG": str(tmp_path / "log"), "PODCTL_PHASE_FILE": str(tmp_path / "phase"),
           "PODCTL_MODEL_REPO": "meta-models/Muse-Glimmer-30B",
           "PODCTL_MODEL_DIR": str(tmp_path / "vol/models/meta-models/Muse-Glimmer-30B"),
           "PODCTL_SERVED_NAME": "muse-glimmer", "PODCTL_ENGINE_ARGS": "--reasoning-parser muse_glimmer",
           "PODCTL_PORT": str(port), **extra_env}
    proc = subprocess.Popen(["bash", "-c", serve_script()], env=env, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(1000):
        ph = (tmp_path / "phase").read_text().strip() if (tmp_path / "phase").exists() else ""
        if ph == "ready" or ph.startswith("failed"):
            break
        time.sleep(0.02)
    os.killpg(proc.pid, 9)
    proc.wait()
    return ph


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_boot_script_downloads_once_then_serves(tmp_path: Path) -> None:
    assert run_boot(tmp_path, free_port()) == "ready"
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls[0] == "hf" and calls[1].startswith("vllm serve ") and "--served-model-name muse-glimmer" in calls[1]
    assert (tmp_path / "vol/models/meta-models/Muse-Glimmer-30B/.podctl-complete").exists()
    # second "fresh pod" with the same volume: no download
    (tmp_path / "calls").unlink()
    (tmp_path / "phase").unlink()
    assert run_boot(tmp_path, free_port()) == "ready"
    assert [c.split()[0] for c in (tmp_path / "calls").read_text().splitlines()] == ["vllm"]
    assert "model already on volume" in (tmp_path / "log").read_text()


def test_boot_script_llamacpp_fetches_files_over_https(tmp_path: Path) -> None:
    repo, files = "meta-models/Muse-Glimmer-1.5-30B-GGUF", ["a.gguf", "mmproj-a.gguf"]
    hub = tmp_path / "hub" / repo / "resolve" / "main"
    hub.mkdir(parents=True)
    for f in files:
        (hub / f).write_text("gguf " + f)
    (hub / "unwanted.gguf").write_text("x")
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a: object) -> None:
            pass

    handler = functools.partial(Quiet, directory=str(tmp_path / "hub"))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    vol = tmp_path / "vol/models" / repo
    env = dict(PODCTL_ENGINE="llama", PODCTL_MODEL_REPO=repo, PODCTL_MODEL_DIR=str(vol),
               PODCTL_MODEL_FILES=" ".join(files), PODCTL_SERVED_NAME="muse-glimmer-1.5",
               PODCTL_ENGINE_ARGS=f"-m {vol}/a.gguf -c 1024", VLLM_API_KEY="pk-x",
               PODCTL_HF_ENDPOINT=f"http://127.0.0.1:{srv.server_address[1]}")
    port = free_port()
    try:
        assert run_boot(tmp_path, port, **env) == "ready"
    finally:
        srv.shutdown()
    assert sorted(x.name for x in vol.iterdir()) == [".podctl-complete", *sorted(files)]
    assert (vol / "a.gguf").read_text() == "gguf a.gguf"
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls == [f"llama-server --alias muse-glimmer-1.5 --host 0.0.0.0 --port {port} "
                     f"-m {vol}/a.gguf -c 1024"]

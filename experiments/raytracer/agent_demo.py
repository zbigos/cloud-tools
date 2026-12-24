#!/usr/bin/env python3
"""Local, money-free demo of the ML-agent runtime.

A ScriptedBackend plays an agent that writes a tiny ray tracer, test-renders
it inside a *real* bubblewrap sandbox, spawns 4 CPU band jobs (they stay
QUEUED -- no CPU executor is attached, so nothing is provisioned), and
finishes. Proves the write/exec/report/spawn loop end to end locally.

    python3 agent_demo.py [--db PATH] [--agents-dir DIR]

Uses a throwaway DB in /tmp unless --db is given.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "orchestrator" / "src"))

from orchestrator import JobStore
from orchestrator.agent import AgentRuntime, ScriptedBackend
from orchestrator.agent.sandbox import BwrapSandbox, sandbox_available
from orchestrator.cpu import CPUJobSpec
from orchestrator.ml import MLJobSpec
from orchestrator.notifications import Router

MINI = '''import sys
w, h = int(sys.argv[1]), int(sys.argv[2])
with open("mini.ppm", "wb") as f:
    f.write(f"P6\\n{w} {h}\\n255\\n".encode())
    for y in range(h):
        for x in range(w):
            f.write(bytes((x * 255 // w, y * 255 // h, 128)))
'''


def build_replies() -> list[str]:
    """What the scripted agent answers, turn by turn."""
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "writing mini ray tracer", "progress_pct": 10}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "mini.py", "content": MINI}}),
        json.dumps({"tool": "exec", "args": {"command": "python3 mini.py 64 32 && head -c 11 mini.ppm"}}),
        json.dumps({"tool": "report_status",
                    "args": {"message": "local test render OK", "progress_pct": 30}}),
    ]
    for i in range(4):
        spec = {"shape": "cpu3c-2", "image": "python:3.12-slim",
                "command": f"python3 mini.py 6400 900  # band {i}",
                "upload": ".",
                "downloads": [{"remote": f"band{i}.ppm", "local": f"band{i}.ppm"}],
                "disk_gb": 10, "lifetime": "terminate_when_done"}
        replies.append(json.dumps({"tool": "spawn_cpu_job", "args": {"spec": spec}}))
    replies.append(json.dumps({"tool": "report_status",
                               "args": {"message": "4 band jobs spawned", "progress_pct": 80}}))
    replies.append(json.dumps({"final": "demo complete: local render verified, 4 band jobs queued"}))
    return replies


def main() -> int:
    """Run the scripted agent and list what it left behind. Returns 1 without bwrap."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=None, help="SQLite path (default: a throwaway temp DB)")
    parser.add_argument("--agents-dir", default=None)
    args = parser.parse_args()

    if not sandbox_available():
        print("bwrap not found; the demo needs a real sandbox", file=sys.stderr)
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="agent-demo-"))
    db_path = Path(args.db) if args.db else tmp / "jobs.db"
    agents_root = Path(args.agents_dir) if args.agents_dir else tmp / "agents"
    store = JobStore(db_path)
    backend = ScriptedBackend(build_replies())
    runtime = AgentRuntime(store, Router(store), backend=backend,
                           transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
                           notify_progress=lambda jid, pct: store.set_progress(jid, pct),
                           sandbox_factory=BwrapSandbox, agents_root=agents_root)
    job = store.create_job(MLJobSpec(prompt="demo: render in 4 bands", model="glimmer-1.5"),
                           owner_id="demo")
    print(f"agent job {job.id} -> {runtime.run(job.id).status.value}")
    for child in store.children(job.id):
        assert isinstance(child.spec, CPUJobSpec)
        print(f"  child {child.name}: {child.status.value} ({child.spec.command})")
    workspace = agents_root / job.id / "workspace"
    print("workspace:", sorted(p.name for p in workspace.iterdir()) if workspace.exists() else "missing")
    if not args.db:
        print(f"(throwaway state in {tmp}; pass --db/--agents-dir to keep it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

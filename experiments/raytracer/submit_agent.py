#!/usr/bin/env python3
"""Queue the 16-band ray-tracer ML job into the daemon's DB. Nothing runs.

The job only starts when the scheduler is running *and* the daemon was
started with `--agent-http` pointing at a model tunnel (e.g. the pod this
session runs on):

    podctl model tunnel 6aphrqomy9ort7 --local-port 8088 &
    PYTHONPATH=... orchestrator --port 8080 --tick 5 --cpu-executor \
        --podctl .../podctl --agent-http http://127.0.0.1:8088

Then start the scheduler in the UI (or set scheduler_running in the DB).
CPU band jobs the agent spawns are dispatched only when automatic pod
creation is allowed, so keep that off until the agent's local test render
looks sane.

    python3 submit_agent.py [--model glimmer-1.5-720kctx] [--db PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "orchestrator" / "src"))

from orchestrator import JobStore, default_db_path
from orchestrator.ml import MLJobSpec

PROMPT = (Path(__file__).resolve().parent / "agent_prompt.md").read_text()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="glimmer-1.5-720kctx")
    parser.add_argument("--db", default=None)
    parser.add_argument("--max-turns", type=int, default=200)
    args = parser.parse_args()

    store = JobStore(args.db) if args.db else JobStore()
    job = store.create_job(
        MLJobSpec(prompt=PROMPT, model=args.model, max_turns=args.max_turns),
        owner_id="operator", name="raytracer-16-band-agent")
    print(f"queued ML job {job.id} ({job.name}) -> {store.path}")
    print("nothing runs until the scheduler + agent runtime are up; "
          "keep auto pod creation off until the agent's local test passes")
    return 0


if __name__ == "__main__":
    sys.exit(main())

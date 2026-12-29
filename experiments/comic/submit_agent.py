#!/usr/bin/env python3
"""Queue the John Paul II comic ML job into the daemon's DB. Nothing runs.

The job only starts when the scheduler is running *and* the daemon was
started with `--agent-http` pointing at a model tunnel (e.g. the pod this
session runs on):

    podctl model tunnel 6aphrqomy9ort7 --local-port 8088 &
    PYTHONPATH=... orchestrator --port 8080 --tick 5 --cpu-executor \
        --podctl .../podctl --agent-http http://127.0.0.1:8088

The parent agent spawns one child ML agent per panel, sequentially.
Child jobs only get assigned when automatic pod creation is allowed
(they need a pod serving their model), so turn that on before starting
the scheduler -- or keep it on and let the children adopt the live pod.

    python3 submit_agent.py [--model glimmer-1.5-720kctx] [--db PATH] [--prompts a|b]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "orchestrator" / "src"))

from orchestrator import JobStore
from orchestrator.ml import PROMPT_VARIANTS, MLJobSpec

HERE = Path(__file__).resolve().parent
PROMPT_FILES = {"a": "agent_prompt.md", "b": "agent_prompt_b.md"}


def main(argv: list[str] | None = None) -> int:
    """Create the job in the daemon's database and say what is needed to run it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="glimmer-1.5-720kctx")
    parser.add_argument("--db", default=None)
    parser.add_argument("--max-turns", type=int, default=150)
    parser.add_argument("--prompts", choices=PROMPT_VARIANTS, default="a",
                        help="prompt variant for the task and the system prompt")
    args = parser.parse_args(argv)

    store = JobStore(args.db) if args.db else JobStore()
    job = store.create_job(
        MLJobSpec(prompt=(HERE / PROMPT_FILES[args.prompts]).read_text(encoding="utf-8"),
                  model=args.model, max_turns=args.max_turns, prompt_variant=args.prompts),
        owner_id="operator", name="johnpaul-comic" + ("" if args.prompts == "a" else f"-{args.prompts}"))
    print(f"queued ML job {job.id} ({job.name}) -> {store.path}")
    print("nothing runs until the scheduler + agent runtime are up; "
          "child panel jobs need automatic pod creation on (they adopt "
          "the live pod serving the model)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

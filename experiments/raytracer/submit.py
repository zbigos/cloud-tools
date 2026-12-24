#!/usr/bin/env python3
"""Submit the 4 band jobs through the orchestrator and watch them land.

Drives OrchestratorApp directly (no HTTP needed): creates one CPU job per
jobs/band*.json, starts the scheduler with a real PodctlExecutor, ticks
until every job is terminal, then prints the notification log.

Run from this directory:

    PYTHONPATH=../../orchestrator/src ../../podctl/.venv/bin/python submit.py

The daemon (if running) shares the same default DB, so the jobs and
notifications also show up in its UI.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from orchestrator.cpu import CPUJobSpec
from orchestrator.daemon import InstanceLock
from orchestrator.cpu_jobs.executor import PodctlExecutor
from orchestrator.server import OrchestratorApp
from orchestrator.store import JobStore, default_db_path

HERE = Path(__file__).parent


def main(argv: list[str] | None = None) -> int:
    """Queue the band jobs and, unless ``--submit-only`` is given, run them. **Rents real pods.**"""
    submit_only = "--submit-only" in (argv or sys.argv[1:])
    store = JobStore(default_db_path())
    app = OrchestratorApp(store, owner_id="user:zbign", tick_seconds=5.0,
                          cpu_executor=PodctlExecutor(base_dir=HERE))
    jobs = []
    for path in sorted((HERE / "jobs").glob("band*.json")):
        spec = CPUJobSpec.from_json(path.read_text())
        jobs.append(store.create_job(spec, owner_id="user:zbign", name=path.stem))
        print(f"submitted {path.name} -> job {jobs[-1].id}")
    if submit_only:
        app.set_auto_pod_creation(False)  # CPU jobs only; no ML pods needed
        print("submit-only: jobs are queued, scheduler left as-is. Start it to run them.")
        return 0
    # The watch loop needs dispatch: auto_pod_creation gates CPU jobs too.
    app.set_auto_pod_creation(True)
    app.set_scheduler_running(True)
    with InstanceLock(store.path):  # not next to a running daemon: use --submit-only for that
        while not all(j.is_terminal for j in (store.get_job(j.id) for j in jobs)) or app.ledger.open_runs():
            app.tick()
            time.sleep(2)
    for job in jobs:
        final = store.get_job(job.id)
        print(f"{final.name}: {final.status.value} exit={final.exit_code} error={final.error}")
    print("\n-- notifications --")
    for n in reversed(store.list_notifications()):
        print(f"{n.created_at.isoformat()} {n.event.value:<16} {n.message} [{n.status}]")
    return 0 if all(store.get_job(j.id).status.value == "succeeded" for j in jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())

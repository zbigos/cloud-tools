"""Commands about one job, or the list of them: ``jobs``, ``show``, ``wait``, ``resume``, ``budget``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace

from ..agent.resume import grant_new_turns
from ..money.ledger import Ledger
from ..money.pools import budget_holder, cost_info
from ..schema import TERMINAL_STATUSES
from ..store import JobError
from .common import Commands, open_store


def cmd_jobs(args: argparse.Namespace) -> int:
    """List the newest jobs, newest first (``--json``: oldest first, as full records)."""
    store = open_store(args)
    jobs = store.list_jobs()
    if args.kind:
        jobs = [j for j in jobs if j.kind.value == args.kind]
    if args.status:
        jobs = [j for j in jobs if j.status.value == args.status]
    jobs = jobs[-args.limit:]
    if args.json:
        print(json.dumps([j.to_dict() for j in jobs], indent=2))
        return 0
    for j in reversed(jobs):
        print(f"{j.id[:8]} {j.name:28s} {j.kind.value:3s} {j.status.value:13s} "
              f"progress={j.progress_pct:g}% pod={j.pod_key or '-'} "
              f"updated={j.updated_at.isoformat()}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    """Print one job as JSON, with its budget, and for an agent the size of its conversation."""
    store = open_store(args)
    job = store.get_job(args.job_id)
    print(json.dumps({**job.to_dict(), **cost_info(store, job)}, indent=2))
    if job.kind.value == "ml":
        ctx = store.get_ml_context(job.id)
        print(f"context: {len(ctx.messages)} messages, version {ctx.version}, "
              f"trace entries: {len(ctx.state.get('trace', []))}")
        if ctx.summary:
            print(f"summary: {ctx.summary}")
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    """Block until the job is over. Exit code 0 only if it succeeded."""
    store = open_store(args)
    while True:
        job = store.get_job(args.job_id)
        if job.status in TERMINAL_STATUSES:
            print(f"{job.id[:8]} {job.name} -> {job.status.value}"
                  + (f" ({job.error})" if job.error else ""))
            return 0 if job.status.value == "succeeded" else 1
        time.sleep(args.poll)


def cmd_resume(args: argparse.Namespace) -> int:
    """Queue a terminal job again. An agent goes on from its last persisted turn."""
    store = open_store(args)
    run = Ledger(store).get(args.job_id)
    if run is not None and run.is_open:
        raise ValueError(f"the pod of job {args.job_id} is still being cleaned up; try again in a moment")
    job = store.requeue(args.job_id)
    if job.kind.value == "ml":
        grant_new_turns(store, job.id)
        print(f"{job.id[:8]} {job.name} -> {job.status.value} (resumes from "
              f"{len(store.get_ml_context(job.id).messages)} persisted messages)")
    else:
        print(f"{job.id[:8]} {job.name} -> {job.status.value}")
    return 0


def cmd_budget(args: argparse.Namespace) -> int:
    """Show an agent's budget, or change it. Applies from the daemon's next tick."""
    store = open_store(args)
    try:
        job = store.get_job(args.job_id)
        holder = budget_holder(store, job)
        if holder is None:
            raise ValueError(f"job {job.id} belongs to no agent, so it has no budget")
        if args.dollars is not None:
            if holder.id != job.id:
                raise ValueError(f"job {job.id} spends the budget of {holder.id}; change that one")
            job = store.change_ml_spec(job.id, lambda spec: replace(spec, budget_usd=args.dollars))
    except (ValueError, JobError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    budget = cost_info(store, job)["budget"]
    print(f"${budget['total_usd']:.2f} budget, ${budget['spent_usd']:.2f} spent, "
          f"${budget['remaining_usd']:.2f} left (held by {holder.id[:8]} {holder.name})")
    return 0


def add_jobs(sub: Commands) -> None:
    """Register ``cloudctl jobs``."""
    jobs = sub.add_parser("jobs", help="list jobs")
    jobs.add_argument("--status", default=None)
    jobs.add_argument("--kind", default=None, choices=["ml", "cpu"])
    jobs.add_argument("--limit", type=int, default=20)
    jobs.add_argument("--json", action="store_true")
    jobs.set_defaults(func=cmd_jobs)


def add_show(sub: Commands) -> None:
    """Register ``cloudctl show``."""
    show = sub.add_parser("show", help="show one job, with its budget")
    show.add_argument("job_id")
    show.set_defaults(func=cmd_show)


def add_wait(sub: Commands) -> None:
    """Register ``cloudctl wait``."""
    wait = sub.add_parser("wait", help="wait for a job to reach a terminal status")
    wait.add_argument("job_id")
    wait.add_argument("--poll", type=float, default=5.0)
    wait.set_defaults(func=cmd_wait)


def add_resume(sub: Commands) -> None:
    """Register ``cloudctl resume``."""
    resume = sub.add_parser("resume", help="queue a terminal job again (an agent resumes from its context)")
    resume.add_argument("job_id")
    resume.set_defaults(func=cmd_resume)


def add_budget(sub: Commands) -> None:
    """Register ``cloudctl budget``."""
    budget = sub.add_parser("budget", help="show or set what an agent's CPU pods may cost")
    budget.add_argument("job_id")
    budget.add_argument("dollars", nargs="?", type=float)
    budget.set_defaults(func=cmd_budget)

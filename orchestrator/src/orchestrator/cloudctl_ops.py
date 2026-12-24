"""The ``cloudctl`` commands that steer the daemon: settings, scheduler, budgets, resume."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from . import settings
from .ledger import Ledger
from .pools import budget_holder, cost_info
from .store import JobError, JobStore


def _store(args: argparse.Namespace) -> JobStore:
    return JobStore(args.db) if args.db else JobStore()


def cmd_show(args: argparse.Namespace) -> int:
    store = _store(args)
    job = store.get_job(args.job_id)
    print(json.dumps({**job.to_dict(), **cost_info(store, job)}, indent=2))
    if job.kind.value == "ml":
        ctx = store.get_ml_context(job.id)
        print(f"context: {len(ctx.messages)} messages, version {ctx.version}, "
              f"trace entries: {len(ctx.state.get('trace', []))}")
        if ctx.summary:
            print(f"summary: {ctx.summary}")
    return 0


def cmd_budget(args: argparse.Namespace) -> int:
    """Show an agent's budget, or change it. Applies from the daemon's next tick."""
    store = _store(args)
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


def cmd_settings(args: argparse.Namespace) -> int:
    """Show the settings, or change one (checked the same way as in the UI)."""
    store = _store(args)
    if not args.key:
        stored = store.list_settings()
        print(json.dumps({key: stored.get(key, f"{s.default:g}") for key, s in settings.SETTINGS.items()}, indent=2))
        return 0
    if args.value is None:
        print(f"usage: cloudctl settings <key> <value> (key={args.key!r})", file=sys.stderr)
        return 2
    try:
        settings.put(store, args.key, args.value)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print(f"{args.key} = {args.value}")
    return 0


def cmd_scheduler(args: argparse.Namespace) -> int:
    """Start/stop/report the scheduler flag, like the buttons in the UI. Applies from the next tick."""
    from .server import SCHEDULER_KEY
    store = _store(args)
    if args.action == "status":
        running = store.get_setting(SCHEDULER_KEY, "0") == "1"
        print("scheduler running" if running else "scheduler stopped")
        return 0
    store.set_setting(SCHEDULER_KEY, "1" if args.action == "start" else "0")
    print(f"scheduler {'running' if args.action == 'start' else 'stopped'}")
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    """Queue a terminal job again. An agent goes on from its last persisted turn."""
    store = _store(args)
    run = Ledger(store).get(args.job_id)
    if run is not None and run.is_open:
        raise ValueError(f"the pod of job {args.job_id} is still being cleaned up; try again in a moment")
    job = store.requeue(args.job_id)
    if job.kind.value == "ml":
        print(f"{job.id[:8]} {job.name} -> {job.status.value} (resumes from "
              f"{len(store.get_ml_context(job.id).messages)} persisted messages)")
    else:
        print(f"{job.id[:8]} {job.name} -> {job.status.value}")
    return 0


def add_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    show = sub.add_parser("show", help="show one job, with its budget")
    show.add_argument("job_id")
    show.set_defaults(func=cmd_show)

    budget = sub.add_parser("budget", help="show or set what an agent's CPU pods may cost")
    budget.add_argument("job_id")
    budget.add_argument("dollars", nargs="?", type=float)
    budget.set_defaults(func=cmd_budget)

    known = "\n".join(f"  {key:26s}{s.help} (default {s.default:g})" for key, s in settings.SETTINGS.items())
    change = sub.add_parser("settings", help="show or change the daemon's settings",
                            formatter_class=argparse.RawDescriptionHelpFormatter, epilog=f"settings:\n{known}")
    change.add_argument("key", nargs="?")
    change.add_argument("value", nargs="?")
    change.set_defaults(func=cmd_settings)

    scheduler = sub.add_parser("scheduler", help="start, stop or report the scheduler")
    scheduler.add_argument("action", choices=["start", "stop", "status"])
    scheduler.set_defaults(func=cmd_scheduler)

    resume = sub.add_parser("resume", help="queue a terminal job again (an agent resumes from its context)")
    resume.add_argument("job_id")
    resume.set_defaults(func=cmd_resume)

"""``cloudctl``: inspect and drive the orchestrator from the terminal.

Read-only inspection of the JobStore (the daemon's scheduler/agent
runtime stays the only writer of job state):

    cloudctl jobs [--status running] [--kind ml] [--limit 20]
    cloudctl show <job_id>
    cloudctl trace <job_id> [--format text|json] [--turn N] [--messages]
    cloudctl state
    cloudctl wait <job_id> [--poll 5]
    cloudctl resume <job_id>
    cloudctl archive --name '*trace-review*' | --older-than 4m [--yes]
    cloudctl unarchive --name '*trace-review*' | --all [--yes]

``trace`` dumps the persisted reasoning trace (raw replies + reasoning
per turn, recorded by the agent runtime) -- the same database values
``read_trace`` exposes to review agents, formatted for a human.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from .ml import MLContext
from .schema import TERMINAL_STATUSES
from .store import JobStore, default_db_path


def _open_store(db: str | None) -> JobStore:
    return JobStore(db) if db else JobStore()


def _cmd_jobs(args: argparse.Namespace) -> int:
    store = _open_store(args.db)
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


def _cmd_show(args: argparse.Namespace) -> int:
    store = _open_store(args.db)
    job = store.get_job(args.job_id)
    print(json.dumps(job.to_dict(), indent=2))
    if job.kind.value == "ml":
        ctx = store.get_ml_context(job.id)
        print(f"context: {len(ctx.messages)} messages, version {ctx.version}, "
              f"trace entries: {len(ctx.state.get('trace', []))}")
        if ctx.summary:
            print(f"summary: {ctx.summary}")
    return 0


def _cmd_trace(args: argparse.Namespace) -> int:
    store = _open_store(args.db)
    job = store.get_job(args.job_id)
    if job.kind.value != "ml":
        raise SystemExit(f"job {job.id} is a {job.kind.value} job; only ML jobs have traces")
    ctx: MLContext = store.get_ml_context(job.id)
    record = {
        "job_id": job.id, "name": job.name, "status": job.status.value,
        "model": job.spec.model, "summary": ctx.summary, "version": ctx.version,
        "trace": ctx.state.get("trace", []),
    }
    if args.messages:
        record["messages"] = [m.to_dict() for m in ctx.messages]
    if args.format == "json":
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return 0
    lines = [f"job {record['job_id']} ({record['name']}) status={record['status']} "
             f"model={record['model']} version={record['version']}"]
    if record["summary"]:
        lines.append(f"summary: {record['summary']}")
    if args.messages:
        for m in ctx.messages:
            suffix = f" [images: {', '.join(i.get('path', '?') for i in m.images)}]" \
                if m.images else ""
            lines.append(f"{m.role}: {m.content}{suffix}")
    for entry in record["trace"]:
        if args.turn is not None and entry.get("turn") != args.turn:
            continue
        lines.append(f"[turn {entry.get('turn')}] action={entry.get('action')}")
        if entry.get("reasoning"):
            lines.append(f"  reasoning: {entry['reasoning']}")
        lines.append(f"  reply: {entry.get('reply', '')}")
    print("\n".join(lines))
    return 0


def _cmd_state(args: argparse.Namespace) -> int:
    # state() needs a running app (external-pod discovery etc.); the
    # JSON the daemon serves on /api/state is the same data. Locally we
    # can only show the store-backed parts, so print job counts.
    store = _open_store(args.db)
    jobs = store.list_jobs()
    counts: dict[str, int] = {}
    for j in jobs:
        counts[j.status.value] = counts.get(j.status.value, 0) + 1
    print(json.dumps({
        "db": str(store.path),
        "jobs": len(jobs), "by_status": counts,
        "pods": len(store.list_pods()),
        "settings": store.list_settings(),
    }, indent=2))
    return 0


def _cmd_wait(args: argparse.Namespace) -> int:
    store = _open_store(args.db)
    while True:
        job = store.get_job(args.job_id)
        if job.status in TERMINAL_STATUSES:
            print(f"{job.id[:8]} {job.name} -> {job.status.value}"
                  + (f" ({job.error})" if job.error else ""))
            return 0 if job.status.value == "succeeded" else 1
        time.sleep(args.poll)


_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)([smhd])?$")
_DURATION_MULT = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def _parse_duration(text: str) -> float:
    """'4m' -> 240s, '1h' -> 3600s, '2d', bare number = seconds."""
    match = _DURATION_RE.match(text.strip())
    if not match:
        raise ValueError(f"duration must be like 4m, 1h, 2d (got {text!r})")
    return float(match.group(1)) * _DURATION_MULT[match.group(2) or "s"]


def _select_jobs(store: JobStore, args: argparse.Namespace) -> list:
    """Jobs matching --name glob and/or --older-than; terminal only by default."""
    import fnmatch
    from datetime import datetime, timedelta, timezone

    jobs = store.list_jobs()
    if args.name:
        jobs = [j for j in jobs if fnmatch.fnmatchcase(j.name or "", args.name)]
    if args.older_than:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=_parse_duration(args.older_than))
        jobs = [j for j in jobs if j.updated_at < cutoff]
    if not args.force:
        jobs = [j for j in jobs if j.is_terminal]
    return jobs


def _cmd_archive(args: argparse.Namespace) -> int:
    if not args.name and not args.older_than:
        raise SystemExit("archive needs --name <glob> and/or --older-than <duration>")
    store = _open_store(args.db)
    jobs = [j for j in _select_jobs(store, args) if not j.archived]
    if not jobs:
        print("no jobs match")
        return 0
    print(f"{len(jobs)} job(s) to archive:")
    for j in reversed(jobs):
        print(f"  {j.id[:8]} {j.name:28s} {j.status.value} updated={j.updated_at.isoformat()}")
    if not args.yes:
        print("dry run: pass --yes to archive (nothing is deleted)")
        return 0
    changed = store.set_archived([j.id for j in jobs], archived=True,
                                 include_non_terminal=args.force)
    print(f"archived {len(changed)} job(s)")
    return 0


def _cmd_unarchive(args: argparse.Namespace) -> int:
    if not args.all and not args.name:
        raise SystemExit("unarchive needs --name <glob> or --all")
    store = _open_store(args.db)
    jobs = store.list_jobs()
    if not args.all:
        import fnmatch
        jobs = [j for j in jobs if fnmatch.fnmatchcase(j.name or "", args.name)]
    jobs = [j for j in jobs if j.archived]
    if not jobs:
        print("no archived jobs match")
        return 0
    print(f"{len(jobs)} archived job(s) to unarchive:")
    for j in reversed(jobs):
        print(f"  {j.id[:8]} {j.name:28s} {j.status.value}")
    if not args.yes:
        print("dry run: pass --yes to unarchive")
        return 0
    changed = store.set_archived([j.id for j in jobs], archived=False)
    print(f"unarchived {len(changed)} job(s)")
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    """Requeue a terminal ML job so the scheduler re-runs it from its
    persisted context (the agent resumes from its last turn)."""
    store = _open_store(args.db)
    job = store.requeue(args.job_id)
    if job.kind.value == "ml":
        print(f"{job.id[:8]} {job.name} -> {job.status.value} (resumes from "
              f"{len(store.get_ml_context(job.id).messages)} persisted messages)")
    else:
        print(f"{job.id[:8]} {job.name} -> {job.status.value}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cloudctl")
    parser.add_argument("--db", default=None,
                        help="SQLite path (default: $ORCHESTRATOR_DB or the XDG default)")
    sub = parser.add_subparsers(dest="command", required=True)

    jobs = sub.add_parser("jobs", help="list jobs")
    jobs.add_argument("--status", default=None)
    jobs.add_argument("--kind", default=None, choices=["ml", "cpu"])
    jobs.add_argument("--limit", type=int, default=20)
    jobs.add_argument("--json", action="store_true")
    jobs.set_defaults(func=_cmd_jobs)

    show = sub.add_parser("show", help="show one job")
    show.add_argument("job_id")
    show.set_defaults(func=_cmd_show)

    trace = sub.add_parser("trace", help="dump a job's recorded reasoning trace")
    trace.add_argument("job_id")
    trace.add_argument("--format", choices=["text", "json"], default="text")
    trace.add_argument("--turn", type=int, default=None,
                       help="only this turn number")
    trace.add_argument("--messages", action="store_true",
                       help="also include the canonical conversation messages")
    trace.set_defaults(func=_cmd_trace)

    state = sub.add_parser("state", help="store summary (db, job counts, pods)")
    state.set_defaults(func=_cmd_state)

    wait = sub.add_parser("wait", help="wait for a job to reach a terminal status")
    wait.add_argument("job_id")
    wait.add_argument("--poll", type=float, default=5.0)
    wait.set_defaults(func=_cmd_wait)

    resume = sub.add_parser("resume", help="requeue a terminal ML job (resumes from context)")
    resume.add_argument("job_id")
    resume.set_defaults(func=_cmd_resume)

    archive = sub.add_parser(
        "archive", help="flag jobs as archived (hidden from dashboard, kept in /archive)")
    archive.add_argument("--name", default=None,
                         help="glob on job name, e.g. '*trace-review*'")
    archive.add_argument("--older-than", default=None,
                         help="only jobs last updated longer ago than this (4m, 1h, 2d)")
    archive.add_argument("--force", action="store_true",
                         help="also archive non-terminal jobs (hidden from Pending/Active)")
    archive.add_argument("--yes", action="store_true",
                         help="actually archive; without it, only list matches")
    archive.set_defaults(func=_cmd_archive)

    unarchive = sub.add_parser("unarchive", help="bring archived jobs back to the dashboard")
    unarchive.add_argument("--name", default=None, help="glob on job name")
    unarchive.add_argument("--all", action="store_true", help="unarchive everything")
    unarchive.add_argument("--yes", action="store_true",
                           help="actually unarchive; without it, only list matches")
    unarchive.set_defaults(func=_cmd_unarchive)

    for cmd in sub.choices.values():
        # SUPPRESS so a --db given before the subcommand is not clobbered
        # by a subparser default; accepted in either position.
        cmd.add_argument("--db", default=argparse.SUPPRESS,
                         help="SQLite path (default: $ORCHESTRATOR_DB or the XDG default)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

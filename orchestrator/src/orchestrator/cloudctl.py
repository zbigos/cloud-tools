"""``cloudctl``: inspect and drive the orchestrator from the terminal.

Read-only inspection of the JobStore (the daemon's scheduler/agent
runtime stays the only writer of job state):

    cloudctl jobs [--status running] [--kind ml] [--limit 20]
    cloudctl show <job_id>
    cloudctl trace <job_id> [--format text|json] [--turn N | --from A --to B]
                            [--messages] [--dump [PATH]]
    cloudctl state
    cloudctl wait <job_id> [--poll 5]
    cloudctl resume <job_id>
    cloudctl scheduler start|stop|status
    cloudctl archive --name '*trace-review*' | --older-than 4m [--yes]
    cloudctl unarchive --name '*trace-review*' | --all [--yes]

``trace`` inspects the persisted reasoning trace (raw replies + reasoning
per turn, recorded by the agent runtime) -- the same database values
``read_trace`` exposes to review agents. With no span flags it prints a
compact overview (counts, token totals, per-turn index); a ``--turn`` or
``--from``/``--to`` span prints those turns in full; ``--messages``
adds the canonical conversation (the same span bounds slice it by
1-based message index); ``--dump`` writes the detail view to a file
(default ``traces/<job_id>.txt``).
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


def _format_elapsed(seconds: float | None) -> str:
    """Compact duration since job creation, e.g. '45s', '12m 03s', '1h 02m 03s'."""
    if seconds is None or seconds < 0:
        return "-"
    total = int(seconds)
    if total >= 3600:
        return f"{total // 3600}h {total % 3600 // 60:02d}m {total % 60:02d}s"
    if total >= 60:
        return f"{total // 60}m {total % 60:02d}s"
    return f"{total}s"


def _compact_action(action: object) -> str:
    """One-token action label for the overview index: tool name, 'final',
    or 'discarded' for replies that never parsed into an action."""
    if action is None:
        return "discarded"
    if isinstance(action, dict):
        if "tool" in action:
            return str(action["tool"])
        if "final" in action:
            return "final"
    return "-"


def _parse_iso(value: str | None):
    from datetime import datetime
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


def _turn_elapsed(job, ctx: MLContext, position: int) -> str:
    """Seconds between job creation and the assistant message for the
    trace entry at 0-based ``position`` (the Nth assistant message
    corresponds to the Nth trace entry, including discarded replies)."""
    assistants = [m for m in ctx.messages if m.role == "assistant"]
    if position >= len(assistants):
        return "-"
    stamp = _parse_iso(assistants[position].created_at)
    if stamp is None or stamp.tzinfo is None:
        return "-"
    return _format_elapsed((stamp - job.created_at).total_seconds())


def _trace_header(job, ctx: MLContext) -> list[str]:
    lines = [f"job {job.id} ({job.name}) status={job.status.value} "
             f"model={job.spec.model} version={ctx.version}",
             f"created={job.created_at.isoformat()} updated={job.updated_at.isoformat()}"]
    if job.error:
        lines.append(f"error: {job.error}")
    if ctx.summary:
        lines.append(f"summary: {ctx.summary}")
    return lines


def _render_overview(job, ctx: MLContext, trace: list[dict]) -> str:
    parse_failures = sum(1 for e in trace if e.get("action") is None)
    disallowed = sum(1 for m in ctx.messages
                     if m.role == "tool" and "is not allowed" in m.content)
    lines = _trace_header(job, ctx)
    lines.append(
        f"turns={len(trace)} messages={len(ctx.messages)} "
        f"parse_failures={parse_failures} disallowed_tool_attempts={disallowed}")
    lines.append(
        f"total_prompt_tokens={sum(e.get('prompt_tokens') or 0 for e in trace)} "
        f"total_completion_tokens={sum(e.get('completion_tokens') or 0 for e in trace)} "
        f"context_tokens={ctx.state.get('context_tokens')} "
        f"total_reply_chars={sum(len(e.get('reply') or '') for e in trace)}")
    rows = []
    for pos, entry in enumerate(trace):
        rows.append((str(entry.get("turn")), _compact_action(entry.get("action")),
                     "-" if entry.get("prompt_tokens") is None
                     else str(entry["prompt_tokens"]),
                     "-" if entry.get("completion_tokens") is None
                     else str(entry["completion_tokens"]),
                     str(len(entry.get("reply") or "")),
                     str(len(entry.get("reasoning") or "")),
                     _turn_elapsed(job, ctx, pos)))
    widths = [max(len(header), *(len(r[i]) for r in rows)) for i, header in enumerate(
        ("turn", "action", "prompt_tok", "compl_tok", "reply_ch", "reason_ch", "elapsed"))]
    fmt = "  ".join(f"{{:{w}s}}" for w in widths)
    lines.append(fmt.format(*("turn", "action", "prompt_tok", "compl_tok",
                              "reply_ch", "reason_ch", "elapsed")))
    lines.extend(fmt.format(*row) for row in rows)
    return "\n".join(lines)


def _render_detail(job, ctx: MLContext, trace: list[dict],
                   messages: list, show_messages: bool,
                   lo: int | None, hi: int | None) -> str:
    lines = _trace_header(job, ctx)
    if show_messages:
        if lo is None and hi is None:
            lines.append("--- messages (all) ---")
        else:
            lines.append(f"--- messages [{lo or 1}-{hi if hi is not None else 'end'}] ---")
        if not messages:
            lines.append("no messages in range")
        for i, m in enumerate(messages, start=1):
            suffix = f" [images: {', '.join(x.get('path', '?') for x in m.images)}]" \
                if m.images else ""
            lines.append(f"[{lo + i - 1 if lo else i}] {m.role}: {m.content}{suffix}")
    if lo is None and hi is None:
        lines.append("--- trace (all turns) ---")
    else:
        lines.append(f"--- trace turns [{lo or 1}-{hi if hi is not None else 'end'}] ---")
    if not trace:
        lines.append("no turns in range")
    for entry in trace:
        meta = ""
        if entry.get("prompt_tokens") is not None:
            meta += f" prompt_tokens={entry['prompt_tokens']}"
        if entry.get("completion_tokens") is not None:
            meta += f" completion_tokens={entry['completion_tokens']}"
        action = "None" if entry.get("action") is None else \
            json.dumps(entry["action"], ensure_ascii=False, default=str)
        lines.append(f"[turn {entry.get('turn')}] action={action}{meta}")
        if entry.get("reasoning"):
            lines.append(f"  reasoning: {entry['reasoning']}")
        lines.append(f"  reply: {entry.get('reply', '')}")
    return "\n".join(lines)


def _cmd_trace(args: argparse.Namespace) -> int:
    from .store import JobNotFoundError

    store = _open_store(args.db)
    try:
        job = store.get_job(args.job_id)
    except JobNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if job.kind.value != "ml":
        print(f"error: job {job.id} is a {job.kind.value} job; only ML jobs have traces",
              file=sys.stderr)
        return 1
    ctx: MLContext = store.get_ml_context(job.id)
    trace: list[dict] = ctx.state.get("trace", [])
    if not trace:
        print(f"error: job {job.id} has no trace entries yet", file=sys.stderr)
        return 1

    # Span bounds (1-based, inclusive). --turn is an alias for --from=--to=N
    # and wins if both are given. --from defaults to 1, --to to the end.
    if args.turn is not None:
        lo = hi = args.turn
    else:
        lo, hi = args.from_, args.to
    if (lo is not None and lo < 1) or (hi is not None and hi < 1) \
            or (lo is not None and hi is not None and lo > hi):
        print(f"error: bad span --from {lo} --to {hi}; bounds are 1-based "
              f"and --from must not exceed --to", file=sys.stderr)
        return 2
    has_span = lo is not None or hi is not None

    def _in_span(number) -> bool:
        return (lo is None or number >= lo) and (hi is None or number <= hi)

    selected_trace = [e for e in trace if isinstance(e.get("turn"), int)
                      and _in_span(e["turn"])]
    selected_messages = [m for i, m in enumerate(ctx.messages, start=1)
                         if _in_span(i)] if args.messages else []

    if args.format == "json":
        record = {
            "job_id": job.id, "name": job.name, "status": job.status.value,
            "model": job.spec.model, "summary": ctx.summary, "version": ctx.version,
            "trace": selected_trace,
        }
        if args.messages:
            record["messages"] = [m.to_dict() for m in selected_messages]
        text = json.dumps(record, indent=2, ensure_ascii=False)
    elif has_span or args.messages or args.dump is not None:
        text = _render_detail(job, ctx, selected_trace, selected_messages,
                              args.messages, lo, hi)
    else:
        text = _render_overview(job, ctx, trace)
    print(text)

    if args.dump is not None:
        if args.dump is True:
            ext = "json" if args.format == "json" else "txt"
            dest = Path("traces") / f"{job.id}.{ext}"
        else:
            dest = Path(args.dump)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {dest}")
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


def _cmd_settings(args: argparse.Namespace) -> int:
    """Show stored settings, or set a known one (validated like the UI)."""
    from .server import (ARCHIVE_THRESHOLD_KEY, DEFAULT_ARCHIVE_THRESHOLD_H,
                         MAX_IN_FLIGHT_ML_KEY)
    store = _open_store(args.db)
    if not args.key:
        stored = store.list_settings()
        print(json.dumps({
            "archive_threshold_h": stored.get(ARCHIVE_THRESHOLD_KEY,
                                              DEFAULT_ARCHIVE_THRESHOLD_H),
            "max_in_flight_ml": stored.get(MAX_IN_FLIGHT_ML_KEY, "1"),
        }, indent=2))
        return 0
    if args.value is None:
        print(f"usage: cloudctl settings <key> <value> (key={args.key!r})",
              file=sys.stderr)
        return 2
    if args.key == "max_in_flight_ml":
        try:
            value = int(args.value)
        except ValueError:
            print(f"max_in_flight_ml must be an integer, got {args.value!r}",
                  file=sys.stderr)
            return 2
        if not 1 <= value <= 16:
            print("max_in_flight_ml must be 1..16", file=sys.stderr)
            return 2
        store.set_setting(MAX_IN_FLIGHT_ML_KEY, str(value))
    elif args.key == "archive_threshold_h":
        try:
            hours = float(args.value)
        except ValueError:
            print(f"archive_threshold_h must be a number, got {args.value!r}",
                  file=sys.stderr)
            return 2
        if not 0 < hours <= 24 * 365:
            print("archive_threshold_h must be 0 < h <= 8760", file=sys.stderr)
            return 2
        store.set_setting(ARCHIVE_THRESHOLD_KEY, str(hours))
    else:
        print(f"unknown setting {args.key!r} (known: max_in_flight_ml, "
              "archive_threshold_h)", file=sys.stderr)
        return 2
    print(f"{args.key} = {args.value}")
    return 0


def _cmd_scheduler(args: argparse.Namespace) -> int:
    """Start/stop/report the scheduler flag (the ``scheduler_running``
    meta setting the daemon's tick consults, same as the UI's
    ``POST /action/scheduler``). Takes effect on the next tick."""
    from .server import SCHEDULER_KEY
    store = _open_store(args.db)
    if args.action == "status":
        running = store.get_setting(SCHEDULER_KEY, "0") == "1"
        print("scheduler running" if running else "scheduler stopped")
        return 0
    store.set_setting(SCHEDULER_KEY, "1" if args.action == "start" else "0")
    print(f"scheduler {'running' if args.action == 'start' else 'stopped'}")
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

    trace = sub.add_parser("trace", help="inspect a job's recorded reasoning trace")
    trace.add_argument("job_id")
    trace.add_argument("--format", choices=["text", "json"], default="text")
    trace.add_argument("--turn", type=int, default=None,
                       help="only this turn number (alias for --from N --to N)")
    trace.add_argument("--from", dest="from_", type=int, default=None, metavar="A",
                       help="first turn/message in the span (1-based, inclusive)")
    trace.add_argument("--to", dest="to", type=int, default=None, metavar="B",
                       help="last turn/message in the span (1-based, inclusive)")
    trace.add_argument("--messages", action="store_true",
                       help="also include the canonical conversation messages "
                            "(the same span slices them by message index)")
    trace.add_argument("--dump", nargs="?", const=True, default=None, metavar="PATH",
                       help="also write the detail view to PATH "
                            "(default: traces/<job_id>.txt, or .json with --format json)")
    trace.set_defaults(func=_cmd_trace)

    state = sub.add_parser("state", help="store summary (db, job counts, pods)")
    state.set_defaults(func=_cmd_state)

    settings = sub.add_parser("settings",
                              help="show daemon settings, or set one: "
                                   "cloudctl settings <key> <value> "
                                   "(keys: max_in_flight_ml, archive_threshold_h)")
    settings.add_argument("key", nargs="?")
    settings.add_argument("value", nargs="?")
    settings.set_defaults(func=_cmd_settings)

    wait = sub.add_parser("wait", help="wait for a job to reach a terminal status")
    wait.add_argument("job_id")
    wait.add_argument("--poll", type=float, default=5.0)
    wait.set_defaults(func=_cmd_wait)

    resume = sub.add_parser("resume", help="requeue a terminal ML job (resumes from context)")
    resume.add_argument("job_id")
    resume.set_defaults(func=_cmd_resume)

    scheduler = sub.add_parser("scheduler",
                               help="start, stop or report the scheduler "
                                    "(writes the scheduler_running setting)")
    scheduler.add_argument("action", choices=["start", "stop", "status"])
    scheduler.set_defaults(func=_cmd_scheduler)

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

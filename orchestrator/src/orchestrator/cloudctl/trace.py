"""``cloudctl trace``: what an agent thought and did, from the database.

These are the raw replies and the reasoning of each turn, as recorded by the agent runtime:
the same values that ``read_trace`` shows to review agents.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ..ml import MLContext, MLJobSpec
from ..store import JobNotFoundError
from .common import Commands, open_store
from .trace_text import render_detail, render_overview


def cmd_trace(args: argparse.Namespace) -> int:
    """Print the overview, or the chosen turns in full. Exit code 1: no such trace, 2: bad span."""
    store = open_store(args)
    try:
        job = store.get_job(args.job_id)
    except JobNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not isinstance(job.spec, MLJobSpec):
        print(f"error: job {job.id} is a {job.kind.value} job; only ML jobs have traces",
              file=sys.stderr)
        return 1
    ctx: MLContext = store.get_ml_context(job.id)
    trace: list[dict[str, Any]] = ctx.state.get("trace", [])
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

    def _in_span(number: int) -> bool:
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
        text = render_detail(job, ctx, selected_trace, selected_messages,
                             args.messages, lo, hi)
    else:
        text = render_overview(job, ctx, trace)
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


def add_trace(sub: Commands) -> None:
    """Register ``cloudctl trace``."""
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
    trace.set_defaults(func=cmd_trace)

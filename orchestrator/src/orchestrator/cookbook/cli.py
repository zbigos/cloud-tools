"""``python -m orchestrator.cookbook`` -- drive the cookbook pipeline.

Usage::

    python -m orchestrator.cookbook synth <out.png> [--variant 1]
    python -m orchestrator.cookbook run <scan.png> [...] \\
        [--model glimmer-1.5-720kctx] [--parallel 2] [--skip-build]

``run`` creates ML jobs in the orchestrator's JobStore (default DB);
the daemon's scheduler + agent runtime drive them. Requires the
daemon to be running with ``--agent-http``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..store import JobStore, default_db_path
from .driver import DriverConfig, run_pages
from .synthetic import make_synthetic_scan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="orchestrator.cookbook")
    sub = parser.add_subparsers(dest="command", required=True)

    synth = sub.add_parser("synth", help="render a synthetic test scan")
    synth.add_argument("out", type=Path)
    synth.add_argument("--variant", type=int, default=1)

    run = sub.add_parser("run", help="run the pipeline for one or more scans")
    run.add_argument("scans", nargs="+", type=Path)
    run.add_argument("--db", default=None,
                     help="SQLite path (default: $ORCHESTRATOR_DB or the XDG default)")
    run.add_argument("--model", default="glimmer-1.5-720kctx")
    run.add_argument("--owner", default="operator")
    run.add_argument("--parallel", type=int, default=1,
                     help="pages in flight at once (1..3); default 1 -- the "
                          "current GPU handles one ML job at a time")
    run.add_argument("--agents-root", type=Path, default=None)
    run.add_argument("--work-root", type=Path, default=Path("work"))
    run.add_argument("--transcripts-dir", type=Path, default=Path("transcripts"))
    run.add_argument("--pages-dir", type=Path, default=Path("pages"))
    run.add_argument("--reviews-dir", type=Path, default=Path("reviews"))
    run.add_argument("--venv-python", default=None,
                     help="python for make_views.py (needs cv2/scipy)")
    run.add_argument("--skip-build", action="store_true")
    run.add_argument("--skip-trace-reviews", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "synth":
        path = make_synthetic_scan(args.out, variant=args.variant)
        print(f"wrote {path}")
        return 0
    cfg = DriverConfig(
        store=JobStore(args.db) if args.db else JobStore(),
        owner_id=args.owner, model=args.model,
        agents_root=args.agents_root or DriverConfig.agents_root,
        work_root=args.work_root, transcripts_dir=args.transcripts_dir,
        pages_dir=args.pages_dir, reviews_dir=args.reviews_dir,
        venv_python=args.venv_python, skip_build=args.skip_build,
        skip_trace_reviews=args.skip_trace_reviews)
    print(f"db: {cfg.store.path}")
    results = run_pages(cfg, args.scans, parallel=args.parallel)
    failed = 0
    for r in results:
        row = (f"{r.stem}: {'OK' if r.ok else 'FAILED'}"
               + (f" verdict={r.verdict}" if r.verdict else "")
               + (f" html={r.html}" if r.html else "")
               + (f" error={r.error}" if r.error else ""))
        print(row, flush=True)
        for warning in r.warnings:
            print(f"  warning: {warning}", flush=True)
        failed += 0 if r.ok else 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

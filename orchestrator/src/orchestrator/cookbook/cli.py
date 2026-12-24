"""``python -m orchestrator.cookbook`` -- drive the cookbook pipeline.

Usage::

    python -m orchestrator.cookbook synth <out.png> [--variant 1]
    python -m orchestrator.cookbook run <scan.png> [...] \\
        [--model glimmer-1.5-720kctx] [--parallel 2] [--skip-build] [--prompts a|b]
    python -m orchestrator.cookbook compare <A.json> <B.json> \\
        [--truth <correct.json>] [--jobs JOB_A JOB_B]

``run`` creates ML jobs in the orchestrator's JobStore (default DB);
the daemon's scheduler + agent runtime drive them. Requires the
daemon to be running with ``--agent-http``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..data_dir import default_agents_root
from ..ml import PROMPT_VARIANTS
from ..store import JobNotFoundError, JobStore
from . import compare
from .config import DriverConfig
from .driver import run_pages
from .synthetic import make_synthetic_scan, write_truth


def build_parser() -> argparse.ArgumentParser:
    """The commands ``synth``, ``run`` and ``compare``."""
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
    run.add_argument("--prompts", choices=PROMPT_VARIANTS, default="a",
                     help="prompt variant for the stages and the system prompt; "
                          "b writes to a b/ subfolder of each output dir")
    run.add_argument("--fresh", action="store_true",
                     help="start new jobs even if the same ones already finished")

    comp = sub.add_parser("compare", help="compare two runs of the same page")
    comp.add_argument("transcripts", nargs="*", type=Path, metavar="JSON",
                      help="the transcriptions of run A and run B")
    comp.add_argument("--truth", type=Path, default=None,
                      help="the correct transcription, to score both runs against")
    comp.add_argument("--jobs", nargs=2, metavar=("JOB_A", "JOB_B"), default=None,
                      help="also compare turns, tokens and errors of two jobs")
    comp.add_argument("--db", default=None)
    return parser


def run_compare(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Print the report on two runs. Input that can't be read ends the program with a usage error."""
    if len(args.transcripts) not in (0, 2) or not (args.transcripts or args.jobs):
        parser.error("compare needs two transcription files, --jobs JOB_A JOB_B, or both")
    if args.truth and not args.transcripts:
        parser.error("--truth needs the two transcription files")
    blocks = []
    try:
        if args.transcripts:
            a, b = (compare.load(path) for path in args.transcripts)
            if args.truth:
                blocks.append(compare.compare_with_truth(a, b, compare.load(args.truth)))
            blocks.append(compare.compare_texts(a, b))
        if args.jobs:
            blocks.append(compare.compare_jobs(JobStore(args.db), *args.jobs))
    except (OSError, ValueError, JobNotFoundError) as e:
        parser.error(str(e))
    print("\n\n".join("\n".join(block) for block in blocks))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one command. Returns 1 if any page failed."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "compare":
        return run_compare(parser, args)
    if args.command == "synth":
        path = make_synthetic_scan(args.out, variant=args.variant)
        print(f"wrote {path} and {write_truth(path, args.variant)}")
        return 0
    cfg = DriverConfig(
        store=JobStore(args.db) if args.db else JobStore(),
        owner_id=args.owner, model=args.model,
        agents_root=args.agents_root or default_agents_root(),
        work_root=args.work_root, transcripts_dir=args.transcripts_dir,
        pages_dir=args.pages_dir, reviews_dir=args.reviews_dir,
        venv_python=args.venv_python, skip_build=args.skip_build,
        skip_trace_reviews=args.skip_trace_reviews,
        prompts=args.prompts, fresh=args.fresh)
    print(f"db: {cfg.store.path}")
    results = run_pages(cfg, args.scans, parallel=args.parallel)
    failed = 0
    for r in results:
        row = (f"{r.stem}: {'OK' if r.ok else 'FAILED'}"
               + (f" verdict={r.verdict}" if r.verdict else "")
               + (f" html={r.html}" if r.html else "")
               + (f" error={r.error}" if r.error else ""))
        print(row, flush=True)
        for name, job_id in r.jobs.items():
            print(f"  job: {name} {job_id}", flush=True)
        for warning in r.warnings:
            print(f"  warning: {warning}", flush=True)
        failed += 0 if r.ok else 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

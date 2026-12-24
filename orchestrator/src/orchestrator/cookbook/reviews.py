"""Checks on the agents themselves. They add warnings to a page's result, and never fail it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..schema import Job
from .config import TRACE_REVIEW_TOOLS, DriverConfig, PageResult
from .prompts import stage_prompt
from .stage_jobs import collect, run_stage, stage_job


def trace_review(cfg: DriverConfig, result: PageResult, stem: str, stage: str,
                 target: Job) -> None:
    """Spawn a trace-review job for a finished stage; never fails the page."""
    if cfg.skip_trace_reviews:
        return
    try:
        job = stage_job(
            cfg, stage=f"{stage}-trace-review", stem=stem, scan=Path(""),
            prompt=stage_prompt(
                cfg.prompts, "trace_review", TRACE_REVIEW_TOOLS, target_job_id=target.id, stage=stage,
                stem=stem, out=f"out/{stem}-{stage}-trace-review.md"),
            allowed_tools=TRACE_REVIEW_TOOLS, parent_job_id=target.id,
            max_turns=40)
        result.jobs[f"{stem}-{stage}-trace-review"] = job.id
        run_stage(cfg, job)
        collect(cfg, job.id, f"out/{stem}-{stage}-trace-review.md",
                cfg.reviews_dir / f"{stem}-{stage}-trace-review.md")
    except Exception as e:  # review is diagnostics, not pipeline
        result.warnings.append(f"trace review for {stage}: {e}")


def check_validator_coverage(result: PageResult, report: dict[str, Any]) -> None:
    """Verify the validator's coverage list matches its claimed counts.

    ``certain_spot_checked`` must equal the sum of ``words_checked``
    over ``coverage`` -- a count that does not match the list is an
    over-claim (measured: ``certain_spot_checked: 33`` with a band
    never viewed). Recorded as a warning, not a failure: the verdict
    still stands, but the over-claim is visible in the run record.
    """
    coverage = report.get("coverage")
    if not isinstance(coverage, list) or not coverage:
        result.warnings.append(
            "validator report has no coverage list; certain_spot_checked "
            "is unverifiable")
        return
    try:
        total = sum(int(entry["words_checked"]) for entry in coverage)
    except (KeyError, TypeError, ValueError):
        result.warnings.append("validator coverage entries lack words_checked")
        return
    claimed = (report.get("stats_checked") or {}).get("certain_spot_checked")
    if claimed != total:
        result.warnings.append(
            f"validator over-claims coverage: certain_spot_checked={claimed} "
            f"but coverage sums to {total}")

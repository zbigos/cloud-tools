"""Driver: run the cookbook pipeline for one or more pages.

Per page, strictly in order (pages run in parallel, stages sequential):

    prep (host) -> transcription ML job -> resolve ML job
        -> apply_resolutions (host) -> validator ML job
        -> [revise: focused re-read ML job] -> build (host)

Trace-review ML jobs (``read_trace`` on the previous stage's job) run
after transcription and after validation. The driver only creates
jobs and waits; the daemon's scheduler + AgentRuntime drive them.

The driver never reads scan images itself. ML-job stage info travels
in ``MLJobSpec.context.state['cookbook']`` so the runtime's
``prepare`` hook can stage inputs however the job was queued.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import stages
from .config import DriverConfig, PageResult, variant_dirs
from .host_steps import run_build, run_prep

MAX_PARALLEL = 3  # never more than 3 ML jobs at a time (GPU slots)


def run_page(cfg: DriverConfig, scan: Path) -> PageResult:
    """Take one scan through all stages. Never raises: what went wrong is in the result."""
    cfg = variant_dirs(cfg)
    result = PageResult(stem=scan.stem, ok=False)
    page = stages.PageRun(cfg, scan, result)
    try:
        run_prep(cfg, scan, page.work_dir)
        cited_crops = stages.transcribe(page)
        stages.resolve(page)
        report = stages.validate(page, cited_crops)
        final_json = stages.revise(page, report)
        result.final_json = str(final_json)
        if not cfg.skip_build:
            result.html = str(run_build(cfg, scan, final_json, page.work_dir))
        result.ok = True
        return result
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"
        return result


def run_pages(cfg: DriverConfig, scans: list[Path], parallel: int = 2) -> list[PageResult]:
    """Run several pages, at most ``parallel`` (<= 3) ML jobs at a time."""
    if parallel < 1 or parallel > MAX_PARALLEL:
        raise ValueError(f"parallel must be 1..{MAX_PARALLEL}, got {parallel}")
    twice = [stem for stem, n in Counter(scan.stem for scan in scans).items() if n > 1]
    if twice:
        raise ValueError(f"scans share a file name, so their outputs would overwrite "
                         f"each other: {', '.join(twice)}")
    if parallel == 1:
        return [run_page(cfg, scan) for scan in scans]
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        return list(pool.map(lambda s: run_page(cfg, s), scans))

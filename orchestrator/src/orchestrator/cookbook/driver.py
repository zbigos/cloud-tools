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

import json
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..schema import Job
from . import prompts as prompt_lib
from .config import (GLYPH_ISSUE_KINDS, IMAGE_ATTACHMENT_CAP, TEXT_TOOLS, TRACE_REVIEW_TOOLS,
                     TRANSCRIPTION_TOOLS, DriverConfig, PageResult, StageFailed, variant_dirs)
from .stage_jobs import collect, collect_any, run_stage, stage_job

MAX_PARALLEL = 3  # never more than 3 ML jobs at a time (GPU slots)


# ------------------------------------------------------------------ helpers --

def _run(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def _run_checked(cfg: DriverConfig, cmd: list[str], *, what: str) -> None:
    proc = _run(cmd)
    if proc.returncode != 0:
        raise StageFailed(
            f"{what} failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}")


def _prompt(cfg: DriverConfig, name: str, tools: Iterable[str], **subs: str) -> str:
    """A stage prompt in the run's variant, with its tool list filled in."""
    return prompt_lib.render_prompt(
        name, cfg.prompts, tools=prompt_lib.render_tool_list(tools, cfg.prompts), **subs)


def _trace_review(cfg: DriverConfig, result: PageResult, stem: str, stage: str,
                  target: Job) -> None:
    """Spawn a trace-review job for a finished stage; never fails the page."""
    if cfg.skip_trace_reviews:
        return
    try:
        job = stage_job(
            cfg, stage=f"{stage}-trace-review", stem=stem, scan=Path(""),
            prompt=_prompt(
                cfg, "trace_review", TRACE_REVIEW_TOOLS, target_job_id=target.id, stage=stage,
                stem=stem, out=f"out/{stem}-{stage}-trace-review.md"),
            allowed_tools=TRACE_REVIEW_TOOLS, parent_job_id=target.id,
            max_turns=40)
        result.jobs[f"{stem}-{stage}-trace-review"] = job.id
        run_stage(cfg, job)
        collect(cfg, job.id, f"out/{stem}-{stage}-trace-review.md",
                cfg.reviews_dir / f"{stem}-{stage}-trace-review.md")
    except Exception as e:  # review is diagnostics, not pipeline
        result.warnings.append(f"trace review for {stage}: {e}")


def _check_validator_coverage(result: PageResult, report: dict[str, Any]) -> None:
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


# -------------------------------------------------------------------- prep --

def run_prep(cfg: DriverConfig, scan: Path, work_dir: Path) -> dict[str, Any]:
    # A page of the same name may have left more bands here than this one has.
    shutil.rmtree(work_dir / "bands_view", ignore_errors=True)
    _run_checked(
        cfg,
        [cfg.python, "-I", str(cfg.toolkit / "prep.py"), str(scan),
         "--work-width", "2200", "--band-height", "1300",
         "--band-overlap", "200", "--band-display-width", "3500",
         "--outdir", str(work_dir)],
        what=f"prep {scan.name}")
    meta: dict[str, Any] = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    return meta


# -------------------------------------------------------------------- build --

def run_build(cfg: DriverConfig, scan: Path, final_json: Path,
              work_dir: Path) -> Path:
    """Deterministic build: validate -> overlays -> strip -> HTML.

    Mirrors toolkit/build_page.sh step for step, with paths
    parameterized instead of the repo-root layout.
    """
    stem = scan.stem
    pages = cfg.pages_dir
    pages.mkdir(parents=True, exist_ok=True)
    _run_checked(cfg, [cfg.python, "-I", str(cfg.toolkit / "validate.py"),
                       str(final_json)], what="build validate")
    _run_checked(cfg, [cfg.venv_python or cfg.python, "-I",
                       str(cfg.toolkit / "make_views.py"), str(scan),
                       str(final_json), "--out-dir", str(pages)],
                 what="build make_views (needs a venv with cv2/scipy)")
    _run_checked(cfg, [cfg.python, "-I", "-c",
                       "from PIL import Image\n"
                       f"im = Image.open({str(work_dir / 'page.jpg')!r})\n"
                       f"im.crop((16, 0, im.width, im.height)).save("
                       f"{str(pages / (stem + '.jpg'))!r}, quality=90)\n"],
                 what="build strip position strip")
    html = pages / f"{stem}.html"
    _run_checked(cfg, [cfg.python, "-I", str(cfg.toolkit / "make_page.py"),
                       str(final_json), str(html)], what="build make_page")
    return html


# ------------------------------------------------------------ revise fixes --

def apply_reread_fixes(data: dict[str, Any], fixes: list[dict[str, Any]],
                       ) -> tuple[dict[str, Any], list[str]]:
    """Apply a re-read job's fixes to a transcription dict.

    Returns (data, errors); invalid fixes are reported, not applied.
    """
    errors: list[str] = []
    for fix in fixes:
        try:
            word = (data["recipes"][fix["recipe"]]["sections"][fix["section"]]
                    ["lines"][fix["line"]]["words"][fix["word_index"]])
        except (KeyError, IndexError, TypeError):
            errors.append(f"{fix}: bad index"); continue
        status = fix.get("status")
        if status not in ("certain", "uncertain", "gave_up"):
            errors.append(f"{fix}: bad status {status!r}"); continue
        if status == "uncertain":
            candidates = fix.get("candidates") or []
            if len(candidates) != 3 or fix.get("text") != candidates[0]:
                errors.append(f"{fix}: uncertain needs 3 candidates with "
                              "text == candidates[0]"); continue
            word.update(text=fix["text"], status="uncertain",
                        candidates=candidates)
        elif status == "gave_up":
            word.update(text="?", status="gave_up")
            word.pop("candidates", None)
        else:
            word.update(text=fix["text"], status="certain")
            word.pop("candidates", None)
    return data, errors


# ------------------------------------------------------------------ run page --

def run_page(cfg: DriverConfig, scan: Path) -> PageResult:
    cfg = variant_dirs(cfg)
    stem = scan.stem
    result = PageResult(stem=stem, ok=False)
    try:
        work_dir = cfg.work_root / stem
        run_prep(cfg, scan, work_dir)
        out_dir = prompt_lib.workspace_path("out", cfg.prompts)
        page_dir = prompt_lib.workspace_path(f"work/{stem}", cfg.prompts)

        # -- transcription -----------------------------------------------
        job = stage_job(
            cfg, stage="transcribe", stem=stem, scan=scan,
            prompt=_prompt(
                cfg, "transcribe", TRANSCRIPTION_TOOLS, stem=stem,
                work_dir=page_dir, out=f"{out_dir}/{stem}.json",
                promotions=f"{out_dir}/{stem}.promotions.json"),
            allowed_tools=TRANSCRIPTION_TOOLS, work_dir=work_dir,
            max_trajectory_attachments=IMAGE_ATTACHMENT_CAP)
        result.jobs[f"{stem}-transcribe"] = job.id
        run_stage(cfg, job)
        collect(cfg, job.id, f"out/{stem}.json",
                cfg.transcripts_dir / f"{stem}.json")
        collect_any(cfg, job.id,
                    [f"out/{stem}.promotions.json",
                     f"out/{stem}.json.promotions.json"],  # legacy literal name
                    cfg.transcripts_dir / f"{stem}.promotions.json")
        _run_checked(cfg, [cfg.python, "-I", str(cfg.toolkit / "validate.py"),
                           str(cfg.transcripts_dir / f"{stem}.json"),
                           "--promotions",
                           str(cfg.transcripts_dir / f"{stem}.promotions.json")],
                     what=f"validate {stem}")
        _trace_review(cfg, result, stem, "transcribe", job)

        # -- resolve (text-only) ------------------------------------------
        job = stage_job(
            cfg, stage="resolve", stem=stem, scan=scan,
            prompt=_prompt(
                cfg, "resolve", TEXT_TOOLS, transcript=f"{out_dir}/{stem}.json",
                out=f"{out_dir}/{stem}.resolutions.json"),
            allowed_tools=TEXT_TOOLS, parent_job_id=result.jobs[f"{stem}-transcribe"],
            extra_inputs={f"out/{stem}.json": cfg.transcripts_dir / f"{stem}.json"},
            max_turns=20)
        result.jobs[f"{stem}-resolve"] = job.id
        run_stage(cfg, job)
        collect(cfg, job.id, f"out/{stem}.resolutions.json",
                cfg.transcripts_dir / f"{stem}.resolutions.json")
        # Only written when there are contradictions, so an old one would linger.
        sidecar = cfg.transcripts_dir / f"{stem}-resolved.json.contradictions.json"
        sidecar.unlink(missing_ok=True)
        _run_checked(cfg, [cfg.python, "-I",
                           str(cfg.toolkit / "apply_resolutions.py"),
                           str(cfg.transcripts_dir / f"{stem}.json"),
                           str(cfg.transcripts_dir / f"{stem}.resolutions.json"),
                           "-o", str(cfg.transcripts_dir / f"{stem}-resolved.json")],
                     what=f"apply_resolutions {stem}")

        # -- validator ----------------------------------------------------
        validator_inputs = {
            f"out/{stem}-resolved.json": cfg.transcripts_dir / f"{stem}-resolved.json",
            f"out/{stem}.promotions.json": cfg.transcripts_dir / f"{stem}.promotions.json",
            f"out/{stem}.resolutions.json": cfg.transcripts_dir / f"{stem}.resolutions.json",
        }
        if sidecar.is_file():
            validator_inputs[f"out/{stem}-resolved.json.contradictions.json"] = sidecar
        job = stage_job(
            cfg, stage="validate", stem=stem, scan=scan,
            prompt=_prompt(
                cfg, "validator", TRANSCRIPTION_TOOLS, stem=stem, work_dir=page_dir,
                transcript=f"{out_dir}/{stem}-resolved.json",
                out=f"{out_dir}/{stem}-resolved.validator.json"),
            allowed_tools=TRANSCRIPTION_TOOLS, work_dir=work_dir,
            parent_job_id=result.jobs[f"{stem}-resolve"],
            extra_inputs=validator_inputs,
            max_trajectory_attachments=IMAGE_ATTACHMENT_CAP)
        result.jobs[f"{stem}-validate"] = job.id
        run_stage(cfg, job)
        report_path = collect(
            cfg, job.id, f"out/{stem}-resolved.validator.json",
            cfg.transcripts_dir / f"{stem}-resolved.validator.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        result.verdict = report.get("verdict")
        _check_validator_coverage(result, report)
        _trace_review(cfg, result, stem, "validate", job)

        # -- revise handling ----------------------------------------------
        issues = report.get("issues") or []
        glyph_issues = [i for i in issues if i.get("kind") in GLYPH_ISSUE_KINDS]
        final_json = cfg.transcripts_dir / f"{stem}-final.json"
        fixlog: dict[str, Any] = {"stem": stem, "verdict": result.verdict,
                                  "issues": issues, "applied": [], "notes": []}
        if glyph_issues:
            issues_path = cfg.transcripts_dir / f"{stem}-issues.json"
            issues_path.write_text(json.dumps(glyph_issues, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
            job = stage_job(
                cfg, stage="reread", stem=stem, scan=scan,
                prompt=_prompt(
                    cfg, "reread", TRANSCRIPTION_TOOLS, stem=stem, work_dir=page_dir,
                    transcript=f"{out_dir}/{stem}-resolved.json",
                    issues=f"{out_dir}/{stem}-issues.json",
                    out=f"{out_dir}/{stem}-reread.json"),
                allowed_tools=TRANSCRIPTION_TOOLS, work_dir=work_dir,
                parent_job_id=result.jobs[f"{stem}-validate"],
                extra_inputs={f"out/{stem}-resolved.json":
                              cfg.transcripts_dir / f"{stem}-resolved.json",
                              f"out/{stem}-issues.json": issues_path},
                max_trajectory_attachments=IMAGE_ATTACHMENT_CAP)
            result.jobs[f"{stem}-reread"] = job.id
            run_stage(cfg, job)
            reread = json.loads(collect(
                cfg, job.id, f"out/{stem}-reread.json",
                cfg.transcripts_dir / f"{stem}-reread.json"
            ).read_text(encoding="utf-8"))
            data = json.loads((cfg.transcripts_dir / f"{stem}-resolved.json")
                              .read_text(encoding="utf-8"))
            data, errors = apply_reread_fixes(data, reread.get("fixes") or [])
            fixlog["applied"] = reread.get("fixes") or []
            fixlog["reread_errors"] = errors
            final_json.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
            if errors:
                result.warnings.append(f"reread fix errors: {errors}")
            _run_checked(cfg, [cfg.python, "-I", str(cfg.toolkit / "validate.py"),
                               str(final_json)], what=f"validate {stem}-final")
        else:
            shutil.copy2(cfg.transcripts_dir / f"{stem}-resolved.json", final_json)
            if issues:
                fixlog["notes"] = ["consistency-only issues recorded; text unchanged"]
        (cfg.transcripts_dir / f"{stem}-fixlog.json").write_text(
            json.dumps(fixlog, ensure_ascii=False, indent=2), encoding="utf-8")
        result.final_json = str(final_json)

        # -- build ---------------------------------------------------------
        if cfg.skip_build:
            result.ok = True
            return result
        result.html = str(run_build(cfg, scan, final_json, work_dir))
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

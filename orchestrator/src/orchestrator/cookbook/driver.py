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
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..ml import MLContext, MLJobSpec
from ..paths import resolve_inside
from ..schema import Job, JobStatus, TERMINAL_STATUSES
from ..store import JobStore
from . import prompts as prompt_lib
from .staging import stage_state, toolkit_dir

MAX_PARALLEL = 3  # never more than 3 ML jobs at a time (GPU slots)

TRANSCRIPTION_TOOLS = ("read_image", "evict_image", "read_file", "write_file",
                       "crop", "validate", "make_view", "report_status",
                       "send_message")
TEXT_TOOLS = ("read_file", "write_file", "find_uncertain", "report_status",
              "send_message")
# Wire-attachment cap for image stages (the 413 was base64 images, not
# tokens -- long text runs are uncapped). Text-only stages leave it unset.
IMAGE_ATTACHMENT_CAP = 10
TRACE_REVIEW_TOOLS = ("read_trace", "read_file", "write_file",
                      "report_status", "send_message")
# Validator issue kinds that need a glyph decision from a re-read agent.
GLYPH_ISSUE_KINDS = frozenset(
    {"wrong_reading", "should_give_up", "should_promote", "ranking",
     "missing_underline"})


class StageFailed(RuntimeError):
    """A stage produced no usable output; the page stops here."""


@dataclass
class DriverConfig:
    store: JobStore
    owner_id: str = "operator"
    model: str = "glimmer-1.5-720kctx"
    agents_root: Path = Path.home() / ".local" / "share" / "orchestrator" / "agents"
    work_root: Path = Path("work")
    transcripts_dir: Path = Path("transcripts")
    pages_dir: Path = Path("pages")
    reviews_dir: Path = Path("reviews")
    toolkit: Path = field(default_factory=toolkit_dir)
    python: str = sys.executable
    venv_python: str | None = None  # for make_views.py (needs cv2/scipy)
    poll_s: float = 5.0
    skip_build: bool = False
    skip_trace_reviews: bool = False
    # Tests inject a waiter that runs the AgentRuntime directly instead
    # of polling for the daemon scheduler to do it.
    waiter: Callable[[JobStore, str], Job] | None = None


@dataclass
class PageResult:
    stem: str
    ok: bool
    error: str | None = None
    jobs: dict[str, str] = field(default_factory=dict)  # stage -> job id
    verdict: str | None = None
    final_json: str | None = None
    html: str | None = None
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ helpers --

def _run(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def _run_checked(cfg: DriverConfig, cmd: list[str], *, what: str) -> None:
    proc = _run(cmd)
    if proc.returncode != 0:
        raise StageFailed(
            f"{what} failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}")


def _wait(cfg: DriverConfig, job_id: str) -> Job:
    if cfg.waiter is not None:
        return cfg.waiter(cfg.store, job_id)
    while True:
        job = cfg.store.get_job(job_id)
        if job.status in TERMINAL_STATUSES:
            return job
        time.sleep(cfg.poll_s)


def _workspace(cfg: DriverConfig, job_id: str) -> Path:
    return cfg.agents_root / job_id / "workspace"


def _collect(cfg: DriverConfig, job_id: str, rel: str, dest: Path) -> Path:
    src = resolve_inside(_workspace(cfg, job_id), rel)  # never a symlink out of it
    if not src.is_file():
        raise StageFailed(f"stage job {job_id} did not produce {rel} (workspace: {src.parent})")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest


def _collect_any(cfg: DriverConfig, job_id: str, rels: list[str], dest: Path) -> Path:
    for rel in rels:
        if (_workspace(cfg, job_id) / rel).is_file():
            return _collect(cfg, job_id, rel, dest)
    raise StageFailed(
        f"stage job {job_id} produced none of {rels} "
        f"(workspace: {_workspace(cfg, job_id)})")


def _stage_job(cfg: DriverConfig, *, stage: str, stem: str, scan: Path,
               prompt: str, allowed_tools: tuple[str, ...],
               parent_job_id: str | None = None,
               work_dir: Path | None = None,
               extra_inputs: dict[str, Path] | None = None,
               max_turns: int | None = None,
               max_trajectory_attachments: int | None = None) -> Job:
    """Reuse an existing stage job when resuming a page, else create one.

    Jobs are named ``<stem>-<stage>``. A job that is queued/running or
    already succeeded is waited on as-is (this is what makes a driver
    restart after a daemon restart safe); a failed/cancelled one is
    replaced with a fresh attempt.
    """
    existing = [j for j in cfg.store.list_jobs() if j.name == f"{stem}-{stage}"]
    if existing:
        latest = existing[-1]
        if latest.status not in (JobStatus.FAILED, JobStatus.CANCELLED):
            return latest
    return _create_stage_job(cfg, stage=stage, stem=stem, scan=scan, prompt=prompt,
                             allowed_tools=allowed_tools,
                             parent_job_id=parent_job_id, work_dir=work_dir,
                             extra_inputs=extra_inputs, max_turns=max_turns,
                             max_trajectory_attachments=max_trajectory_attachments)


def _create_stage_job(cfg: DriverConfig, *, stage: str, stem: str, scan: Path,
                      prompt: str, allowed_tools: tuple[str, ...],
                      parent_job_id: str | None = None,
                      work_dir: Path | None = None,
                      extra_inputs: dict[str, Path] | None = None,
                      max_turns: int | None = None,
                      max_trajectory_attachments: int | None = None) -> Job:
    inputs: dict[str, Path] = {
        "vocabulary.md": cfg.toolkit / "vocabulary.md",
        "schema.json": cfg.toolkit / "schema.json",
    }
    inputs.update(extra_inputs or {})
    # Resolve to absolute: the daemon's CWD differs from the driver's,
    # and the prepare hook reads these paths from the daemon side.
    inputs = {dest: src.resolve() for dest, src in inputs.items()}
    spec = MLJobSpec(
        prompt=prompt, model=cfg.model, allowed_tools=allowed_tools,
        max_turns=max_turns,
        max_trajectory_attachments=max_trajectory_attachments,
        context=MLContext(state={"cookbook": stage_state(
            stage=stage, stem=stem, scan=scan.resolve(),
            work_dir=work_dir.resolve() if work_dir else None, inputs=inputs)}))
    return cfg.store.create_job(spec, owner_id=cfg.owner_id,
                                parent_job_id=parent_job_id, name=f"{stem}-{stage}")


def _run_stage(cfg: DriverConfig, job: Job) -> Job:
    done = _wait(cfg, job.id)
    if done.status is not JobStatus.SUCCEEDED:
        raise StageFailed(
            f"stage {job.name} ({job.id}) ended {done.status.value}"
            + (f": {done.error}" if done.error else ""))
    return done


def _trace_review(cfg: DriverConfig, result: PageResult, stem: str, stage: str,
                  target: Job) -> None:
    """Spawn a trace-review job for a finished stage; never fails the page."""
    if cfg.skip_trace_reviews:
        return
    try:
        job = _stage_job(
            cfg, stage=f"{stage}-trace-review", stem=stem, scan=Path(""),
            prompt=prompt_lib.render_prompt(
                "trace_review", target_job_id=target.id, stage=stage,
                stem=stem, out=f"out/{stem}-{stage}-trace-review.md",
                tools=prompt_lib.render_tool_list(TRACE_REVIEW_TOOLS)),
            allowed_tools=TRACE_REVIEW_TOOLS, parent_job_id=target.id,
            max_turns=40)
        result.jobs[job.name] = job.id
        _run_stage(cfg, job)
        _collect(cfg, job.id, f"out/{stem}-{stage}-trace-review.md",
                 cfg.reviews_dir / f"{stem}-{stage}-trace-review.md")
    except Exception as e:  # review is diagnostics, not pipeline
        result.warnings.append(f"trace review for {stage}: {e}")


def _check_validator_coverage(result: PageResult, report: dict) -> None:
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

def run_prep(cfg: DriverConfig, scan: Path, work_dir: Path) -> dict:
    _run_checked(
        cfg,
        [cfg.python, "-I", str(cfg.toolkit / "prep.py"), str(scan),
         "--work-width", "2200", "--band-height", "1300",
         "--band-overlap", "200", "--band-display-width", "3500",
         "--outdir", str(work_dir)],
        what=f"prep {scan.name}")
    return json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))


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

def apply_reread_fixes(data: dict, fixes: list[dict]) -> tuple[dict, list[str]]:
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
    stem = scan.stem
    result = PageResult(stem=stem, ok=False)
    try:
        work_dir = cfg.work_root / stem
        run_prep(cfg, scan, work_dir)
        out_dir = "/workspace/out"

        # -- transcription -----------------------------------------------
        job = _stage_job(
            cfg, stage="transcribe", stem=stem, scan=scan,
            prompt=prompt_lib.render_prompt(
                "transcribe", stem=stem,
                work_dir=f"/workspace/work/{stem}", out=f"{out_dir}/{stem}.json",
                promotions=f"{out_dir}/{stem}.promotions.json",
                tools=prompt_lib.render_tool_list(TRANSCRIPTION_TOOLS)),
            allowed_tools=TRANSCRIPTION_TOOLS, work_dir=work_dir,
            max_trajectory_attachments=IMAGE_ATTACHMENT_CAP)
        result.jobs[job.name] = job.id
        _run_stage(cfg, job)
        _collect(cfg, job.id, f"out/{stem}.json",
                 cfg.transcripts_dir / f"{stem}.json")
        _collect_any(cfg, job.id,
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
        job = _stage_job(
            cfg, stage="resolve", stem=stem, scan=scan,
            prompt=prompt_lib.render_prompt(
                "resolve", transcript=f"{out_dir}/{stem}.json",
                out=f"{out_dir}/{stem}.resolutions.json",
                tools=prompt_lib.render_tool_list(TEXT_TOOLS)),
            allowed_tools=TEXT_TOOLS, parent_job_id=result.jobs[f"{stem}-transcribe"],
            extra_inputs={f"out/{stem}.json": cfg.transcripts_dir / f"{stem}.json"},
            max_turns=20)
        result.jobs[job.name] = job.id
        _run_stage(cfg, job)
        _collect(cfg, job.id, f"out/{stem}.resolutions.json",
                 cfg.transcripts_dir / f"{stem}.resolutions.json")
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
        sidecar = cfg.transcripts_dir / f"{stem}-resolved.json.contradictions.json"
        if sidecar.is_file():
            validator_inputs[f"out/{stem}-resolved.json.contradictions.json"] = sidecar
        job = _stage_job(
            cfg, stage="validate", stem=stem, scan=scan,
            prompt=prompt_lib.render_prompt(
                "validator", stem=stem, work_dir=f"/workspace/work/{stem}",
                transcript=f"{out_dir}/{stem}-resolved.json",
                out=f"{out_dir}/{stem}-resolved.validator.json",
                tools=prompt_lib.render_tool_list(TRANSCRIPTION_TOOLS)),
            allowed_tools=TRANSCRIPTION_TOOLS, work_dir=work_dir,
            parent_job_id=result.jobs[f"{stem}-resolve"],
            extra_inputs=validator_inputs,
            max_trajectory_attachments=IMAGE_ATTACHMENT_CAP)
        result.jobs[job.name] = job.id
        _run_stage(cfg, job)
        report_path = _collect(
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
        fixlog: dict = {"stem": stem, "verdict": result.verdict,
                        "issues": issues, "applied": [], "notes": []}
        if glyph_issues:
            issues_path = cfg.transcripts_dir / f"{stem}-issues.json"
            issues_path.write_text(json.dumps(glyph_issues, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
            job = _stage_job(
                cfg, stage="reread", stem=stem, scan=scan,
                prompt=prompt_lib.render_prompt(
                    "reread", stem=stem, work_dir=f"/workspace/work/{stem}",
                    transcript=f"{out_dir}/{stem}-resolved.json",
                    issues=f"{out_dir}/{stem}-issues.json",
                    out=f"{out_dir}/{stem}-reread.json",
                    tools=prompt_lib.render_tool_list(TRANSCRIPTION_TOOLS)),
                allowed_tools=TRANSCRIPTION_TOOLS, work_dir=work_dir,
                parent_job_id=result.jobs[f"{stem}-validate"],
                extra_inputs={f"out/{stem}-resolved.json":
                              cfg.transcripts_dir / f"{stem}-resolved.json",
                              f"out/{stem}-issues.json": issues_path},
                max_trajectory_attachments=IMAGE_ATTACHMENT_CAP)
            result.jobs[job.name] = job.id
            _run_stage(cfg, job)
            reread = json.loads(_collect(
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
    if not scans:
        return []
    if parallel == 1:
        return [run_page(cfg, scan) for scan in scans]
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        return list(pool.map(lambda s: run_page(cfg, s), scans))

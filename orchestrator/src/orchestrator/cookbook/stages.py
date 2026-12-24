"""The agent stages of one page, in order: transcribe, resolve, validate, revise.

Each stage renders its prompt, runs one ML job, copies the job's output from its workspace to
``transcripts_dir`` and checks it there. Raises ``StageFailed`` when there is nothing usable
to go on with; :func:`~orchestrator.cookbook.driver.run_page` calls them and handles that.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import IMAGE_ATTACHMENT_CAP, TEXT_TOOLS, TRANSCRIPTION_TOOLS, DriverConfig, PageResult
from .evidence import collect_cited_crops
from .fixes import apply_reread_fixes, reread_issues
from .host_steps import run_checked
from .prompts import stage_prompt, workspace_path
from .reviews import check_validator_coverage, trace_review
from .stage_jobs import collect, collect_any, run_stage, stage_job, workspace


@dataclass(frozen=True)
class PageRun:
    """One page on its way through the pipeline, and where its files are."""

    cfg: DriverConfig
    scan: Path
    result: PageResult  # filled in as the stages go

    @property
    def stem(self) -> str:
        """The scan's file name without its suffix. All output files are named after it."""
        return self.scan.stem

    @property
    def work_dir(self) -> Path:
        """What prep wrote, on the host."""
        return self.cfg.work_root / self.stem

    @property
    def out_dir(self) -> str:
        """``out/`` as this variant's prompts spell it."""
        return workspace_path("out", self.cfg.prompts)

    @property
    def page_dir(self) -> str:
        """The prep output inside a workspace, as this variant's prompts spell it."""
        return workspace_path(f"work/{self.stem}", self.cfg.prompts)

    def transcript(self, suffix: str) -> Path:
        """``<transcripts_dir>/<stem><suffix>``."""
        return self.cfg.transcripts_dir / f"{self.stem}{suffix}"

    def prompt(self, name: str, tools: Iterable[str], **subs: str) -> str:
        """A stage prompt in this run's variant."""
        return stage_prompt(self.cfg.prompts, name, tools, **subs)


def transcribe(page: PageRun) -> dict[str, Path]:
    """Read the page. Returns the crops that the promotion log cites, as stage inputs."""
    cfg, stem = page.cfg, page.stem
    job = stage_job(
        cfg, stage="transcribe", stem=stem, scan=page.scan,
        prompt=page.prompt(
            "transcribe", TRANSCRIPTION_TOOLS, stem=stem,
            work_dir=page.page_dir, out=f"{page.out_dir}/{stem}.json",
            promotions=f"{page.out_dir}/{stem}.promotions.json"),
        allowed_tools=TRANSCRIPTION_TOOLS, work_dir=page.work_dir,
        max_trajectory_attachments=IMAGE_ATTACHMENT_CAP)
    page.result.jobs[f"{stem}-transcribe"] = job.id
    run_stage(cfg, job)
    collect(cfg, job.id, f"out/{stem}.json", page.transcript(".json"))
    collect_any(cfg, job.id,
                [f"out/{stem}.promotions.json",
                 f"out/{stem}.json.promotions.json"],  # legacy literal name
                page.transcript(".promotions.json"))
    run_checked([cfg.python, "-I", str(cfg.toolkit / "validate.py"), str(page.transcript(".json")),
                 "--promotions", str(page.transcript(".promotions.json"))],
                what=f"validate {stem}")
    cited_crops = collect_cited_crops(
        workspace(cfg, job.id), page.transcript(".promotions.json"), page.transcript(".evidence"),
        reserved={f"work/{stem}/{p.relative_to(page.work_dir)}" for p in page.work_dir.rglob("*")})
    trace_review(cfg, page.result, stem, "transcribe", job)
    return cited_crops


def _contradictions(page: PageRun) -> Path:
    """Written next to the resolved transcription by apply_resolutions.py, if there are any."""
    return page.transcript("-resolved.json.contradictions.json")


def resolve(page: PageRun) -> None:
    """Settle uncertain words from the text alone, without looking at the scan."""
    cfg, stem = page.cfg, page.stem
    job = stage_job(
        cfg, stage="resolve", stem=stem, scan=page.scan,
        prompt=page.prompt(
            "resolve", TEXT_TOOLS, transcript=f"{page.out_dir}/{stem}.json",
            out=f"{page.out_dir}/{stem}.resolutions.json"),
        allowed_tools=TEXT_TOOLS, parent_job_id=page.result.jobs[f"{stem}-transcribe"],
        extra_inputs={f"out/{stem}.json": page.transcript(".json")},
        max_turns=20)
    page.result.jobs[f"{stem}-resolve"] = job.id
    run_stage(cfg, job)
    collect(cfg, job.id, f"out/{stem}.resolutions.json", page.transcript(".resolutions.json"))
    # Only written when there are contradictions, so an old one would linger.
    _contradictions(page).unlink(missing_ok=True)
    run_checked([cfg.python, "-I", str(cfg.toolkit / "apply_resolutions.py"),
                 str(page.transcript(".json")), str(page.transcript(".resolutions.json")),
                 "-o", str(page.transcript("-resolved.json"))],
                what=f"apply_resolutions {stem}")


def validate(page: PageRun, cited_crops: dict[str, Path]) -> dict[str, Any]:
    """Have another agent check the result against the scan. Returns its report."""
    cfg, stem = page.cfg, page.stem
    inputs = {
        **cited_crops,
        f"out/{stem}-resolved.json": page.transcript("-resolved.json"),
        f"out/{stem}.promotions.json": page.transcript(".promotions.json"),
        f"out/{stem}.resolutions.json": page.transcript(".resolutions.json"),
    }
    if _contradictions(page).is_file():
        inputs[f"out/{stem}-resolved.json.contradictions.json"] = _contradictions(page)
    job = stage_job(
        cfg, stage="validate", stem=stem, scan=page.scan,
        prompt=page.prompt(
            "validator", TRANSCRIPTION_TOOLS, stem=stem, work_dir=page.page_dir,
            transcript=f"{page.out_dir}/{stem}-resolved.json",
            out=f"{page.out_dir}/{stem}-resolved.validator.json"),
        allowed_tools=TRANSCRIPTION_TOOLS, work_dir=page.work_dir,
        parent_job_id=page.result.jobs[f"{stem}-resolve"],
        extra_inputs=inputs,
        max_trajectory_attachments=IMAGE_ATTACHMENT_CAP)
    page.result.jobs[f"{stem}-validate"] = job.id
    run_stage(cfg, job)
    report_path = collect(cfg, job.id, f"out/{stem}-resolved.validator.json",
                          page.transcript("-resolved.validator.json"))
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    page.result.verdict = report.get("verdict")
    check_validator_coverage(page.result, report)
    trace_review(cfg, page.result, stem, "validate", job)
    return report


def revise(page: PageRun, report: dict[str, Any]) -> Path:
    """Write the final transcription, after a re-read of the words the validator doubts.

    What was changed and why goes to ``<stem>-fixlog.json``."""
    issues = report.get("issues") or []
    glyph_issues = reread_issues(issues)
    final_json = page.transcript("-final.json")
    fixlog: dict[str, Any] = {"stem": page.stem, "verdict": page.result.verdict,
                              "issues": issues, "applied": [], "notes": []}
    if glyph_issues:
        _reread(page, glyph_issues, final_json, fixlog)
    else:
        shutil.copy2(page.transcript("-resolved.json"), final_json)
        if issues:
            fixlog["notes"] = ["consistency-only issues recorded; text unchanged"]
    page.transcript("-fixlog.json").write_text(
        json.dumps(fixlog, ensure_ascii=False, indent=2), encoding="utf-8")
    return final_json


def _reread(page: PageRun, glyph_issues: list[dict[str, Any]], final_json: Path,
            fixlog: dict[str, Any]) -> None:
    """Ask an agent to look at the doubtful words again, and apply its answers."""
    cfg, stem = page.cfg, page.stem
    issues_path = page.transcript("-issues.json")
    issues_path.write_text(json.dumps(glyph_issues, ensure_ascii=False, indent=2), encoding="utf-8")
    job = stage_job(
        cfg, stage="reread", stem=stem, scan=page.scan,
        prompt=page.prompt(
            "reread", TRANSCRIPTION_TOOLS, stem=stem, work_dir=page.page_dir,
            transcript=f"{page.out_dir}/{stem}-resolved.json",
            issues=f"{page.out_dir}/{stem}-issues.json",
            out=f"{page.out_dir}/{stem}-reread.json"),
        allowed_tools=TRANSCRIPTION_TOOLS, work_dir=page.work_dir,
        parent_job_id=page.result.jobs[f"{stem}-validate"],
        extra_inputs={f"out/{stem}-resolved.json": page.transcript("-resolved.json"),
                      f"out/{stem}-issues.json": issues_path},
        max_trajectory_attachments=IMAGE_ATTACHMENT_CAP)
    page.result.jobs[f"{stem}-reread"] = job.id
    run_stage(cfg, job)
    reread = json.loads(collect(cfg, job.id, f"out/{stem}-reread.json",
                                page.transcript("-reread.json")).read_text(encoding="utf-8"))
    data = json.loads(page.transcript("-resolved.json").read_text(encoding="utf-8"))
    data, errors = apply_reread_fixes(data, reread.get("fixes") or [])
    fixlog["applied"] = reread.get("fixes") or []
    fixlog["reread_errors"] = errors
    final_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if errors:
        page.result.warnings.append(f"reread fix errors: {errors}")
    run_checked([cfg.python, "-I", str(cfg.toolkit / "validate.py"), str(final_json)],
                what=f"validate {stem}-final")

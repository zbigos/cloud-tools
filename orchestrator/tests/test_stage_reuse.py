"""Which finished jobs a cookbook run may reuse, and where each variant writes."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from orchestrator import JobStore
from orchestrator.cookbook import driver
from orchestrator.cookbook.cli import main
from orchestrator.cookbook.config import DriverConfig, PageResult
from orchestrator.cookbook.driver import run_page, run_pages
from orchestrator.ml import MLJobSpec
from orchestrator.schema import Job, JobStatus

WORD = {"text": "x", "status": "certain"}


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DriverConfig:
    """A driver whose jobs finish at once; each transcription names its own job."""

    def fake_prep(cfg: DriverConfig, scan: Path, work_dir: Path) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "meta.json").write_text("{}")
        return {}

    def finish(store: JobStore, job_id: str) -> Job:
        job = store.get_job(job_id)
        if job.is_terminal:
            return job
        assert isinstance(job.spec, MLJobSpec)
        cookbook = job.spec.context.state["cookbook"]
        stem, stage = cookbook["stem"], cookbook["stage"]
        page = {"recipes": [{"sections": [{"heading": "h", "lines": [
            {"words": [{**WORD, "text": job_id}]}]}]}]}
        outputs: dict[str, dict[str, Any]] = {
            "transcribe": {f"{stem}.json": page, f"{stem}.promotions.json": []},
            "resolve": {f"{stem}.resolutions.json": {"resolutions": [], "contradictions": []}},
            "validate": {f"{stem}-resolved.validator.json": {"verdict": "accept", "issues": []}},
        }
        out = tmp_path / "agents" / job_id / "workspace" / "out"
        out.mkdir(parents=True)
        for name, data in outputs[stage].items():
            (out / name).write_text(json.dumps(data))
        for status in (JobStatus.PROVISIONING, JobStatus.RUNNING, JobStatus.SUCCEEDED):
            store.update_status(job_id, status)
        return store.get_job(job_id)

    monkeypatch.setattr(driver, "run_prep", fake_prep)
    return DriverConfig(
        store=JobStore(tmp_path / "jobs.db"), agents_root=tmp_path / "agents",
        work_root=tmp_path / "work", transcripts_dir=tmp_path / "transcripts",
        pages_dir=tmp_path / "pages", reviews_dir=tmp_path / "reviews",
        skip_build=True, skip_trace_reviews=True, waiter=finish)


def make_scan(folder: Path, content: bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    scan = folder / "page1.png"
    scan.write_bytes(content)
    return scan


def run(cfg: DriverConfig, scan: Path) -> PageResult:
    result = run_page(cfg, scan)
    assert result.ok, result.error
    return result


def test_two_scans_with_the_same_name_do_not_share_jobs(cfg: DriverConfig, tmp_path: Path) -> None:
    first = run(cfg, make_scan(tmp_path / "book1", b"one"))
    second = run(cfg, make_scan(tmp_path / "book2", b"two"))
    assert set(first.jobs) == set(second.jobs)
    assert not set(first.jobs.values()) & set(second.jobs.values())


def test_rerun_of_the_same_page_reuses_every_job(cfg: DriverConfig, tmp_path: Path) -> None:
    scan = make_scan(tmp_path / "book1", b"one")
    first = run(cfg, scan)
    assert run(cfg, scan).jobs == first.jobs
    assert run(replace(cfg, fresh=True), scan).jobs != first.jobs


@pytest.mark.parametrize("change", [{"model": "other"}, {"prompts": "b"}])
def test_changed_run_gets_new_jobs(cfg: DriverConfig, tmp_path: Path, change: dict[str, Any]) -> None:
    scan = make_scan(tmp_path / "book1", b"one")
    first = run(cfg, scan)
    second = run(replace(cfg, **change), scan)
    assert not set(first.jobs.values()) & set(second.jobs.values())


def test_job_without_a_fingerprint_is_never_reused(cfg: DriverConfig, tmp_path: Path) -> None:
    old = cfg.store.create_job(MLJobSpec(prompt="old", model=cfg.model), owner_id="operator",
                               name="page1-transcribe")
    assert old.id not in run(cfg, make_scan(tmp_path / "book1", b"one")).jobs.values()


def test_b_keeps_its_own_outputs_and_records_its_variant(cfg: DriverConfig, tmp_path: Path) -> None:
    scan = make_scan(tmp_path / "book1", b"one")
    run(cfg, scan)
    final = tmp_path / "transcripts" / "page1-final.json"
    before = final.read_bytes()
    result = run(replace(cfg, prompts="b"), scan)
    assert final.read_bytes() == before
    assert result.final_json == str(tmp_path / "transcripts" / "b" / "page1-final.json")
    assert (tmp_path / "work" / "b" / "page1" / "meta.json").is_file()
    for job_id in result.jobs.values():
        job = cfg.store.get_job(job_id)
        assert isinstance(job.spec, MLJobSpec) and job.spec.prompt_variant == "b"
        assert cfg.store.get_ml_context(job_id).state["cookbook"]["prompts"] == "b"
        assert job.name is not None and job.name.endswith("-b")


def test_scans_that_share_a_name_are_refused_in_one_run(cfg: DriverConfig, tmp_path: Path) -> None:
    scans = [make_scan(tmp_path / "book1", b"one"), make_scan(tmp_path / "book2", b"two")]
    with pytest.raises(ValueError, match="page1"):
        run_pages(cfg, scans)


def test_cli_passes_the_variant_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[DriverConfig] = []

    def fake_run_pages(cfg: DriverConfig, scans: list[Path], parallel: int) -> list[PageResult]:
        seen.append(cfg)
        return []

    monkeypatch.setattr("orchestrator.cookbook.cli.run_pages", fake_run_pages)
    db = str(tmp_path / "jobs.db")
    assert main(["run", "x.png", "--db", db]) == 0
    assert main(["run", "x.png", "--db", db, "--prompts", "b"]) == 0
    assert [cfg.prompts for cfg in seen] == ["a", "b"]

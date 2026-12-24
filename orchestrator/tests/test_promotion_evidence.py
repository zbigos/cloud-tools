"""The promotion log: checked for the transcriber, then again for the validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PIL")

from agent_helpers import Agent, call
from orchestrator import Job, MLContext
from orchestrator.cookbook import synthetic
from orchestrator.cookbook.evidence import collect_cited_crops
from orchestrator.cookbook.staging import prepare_hook, stage_state

CROP = "work/synth/crops/line04.jpg"
PAGE = {"recipes": [{"sections": [{"heading": "h", "lines": [
    {"words": [{"text": "mąki", "status": "certain"}]}]}]}]}
ENTRY = {"recipe": 0, "section": 0, "line": 0, "word_index": 0, "text": "mąki", "reason": "clear"}
CHECK = call("validate", path="out/synth.json", promotions="out/synth.promotions.json")
READ_BACK = call("read_file", path="out/synth.json")
MAKE_CROP = call("crop", name="line04", x0=100, y0=100, x1=300, y1=200)


class Pipeline:
    def __init__(self, tmp_path: Path) -> None:
        self.agent = Agent(tmp_path)
        self.scan = synthetic.make_synthetic_scan(tmp_path / "synth.png")
        self.log = tmp_path / "synth.promotions.json"
        self.page = tmp_path / "synth.json"
        self.page.write_text(json.dumps(PAGE))
        self.evidence = tmp_path / "evidence"

    def stage(self, log: list[dict[str, Any]], *replies: str,
              inputs: dict[str, Path] | None = None) -> tuple[Job, list[dict[str, Any]]]:
        self.log.write_text(json.dumps(log))
        state = stage_state(stage="s", stem="synth", scan=self.scan, inputs={
            **(inputs or {}), "out/synth.json": self.page, "out/synth.promotions.json": self.log})
        job = self.agent.job(context=MLContext(state={"cookbook": state}))
        results, _ = self.agent.run(job, *replies, prepare=prepare_hook)
        return job, results


@pytest.fixture
def pipeline(tmp_path: Path) -> Pipeline:
    return Pipeline(tmp_path)


def test_validator_passes_once_it_has_opened_the_cited_crops(pipeline: Pipeline) -> None:
    log = [{**ENTRY, "crop": f"/workspace/{CROP}"}]
    transcriber, results = pipeline.stage(
        log, MAKE_CROP, READ_BACK, CHECK, call("read_image", path=CROP), CHECK)
    assert "never read" in results[2]["promotion_problems"][0]  # as strict as before
    assert results[-1]["ok"] is True, results[-1]

    inputs = collect_cited_crops(pipeline.agent.workspace(transcriber), pipeline.log, pipeline.evidence)
    assert set(inputs) == {CROP, "work/synth/crops/manifest.json"}
    _, results = pipeline.stage(
        log, READ_BACK, CHECK, call("read_image", path=CROP), CHECK, inputs=inputs)
    assert results[1]["ok"] is False and "never read" in results[1]["promotion_problems"][0]
    assert results[-1]["ok"] is True, results[-1]


def test_only_crops_the_tool_made_become_evidence(pipeline: Pipeline, tmp_path: Path) -> None:
    transcriber, _ = pipeline.stage([], MAKE_CROP, call("write_file", path="fake.jpg", content="x"))
    workspace = pipeline.agent.workspace(transcriber)
    (workspace / "work/synth/crops/link.jpg").symlink_to(pipeline.scan)
    cited = [CROP, "fake.jpg", "gone.jpg", "work/synth/crops/link.jpg", "../../x.jpg", None, 3]
    log = tmp_path / "log.json"
    log.write_text(json.dumps([{**ENTRY, "crop": crop} for crop in cited]))
    assert set(collect_cited_crops(workspace, log, pipeline.evidence)) == {
        CROP, "work/synth/crops/manifest.json"}
    assert collect_cited_crops(workspace, log, pipeline.evidence, reserved={CROP}) == {}
    assert not pipeline.evidence.exists()  # nothing left from the first call


def test_errors_name_the_required_keys(pipeline: Pipeline) -> None:
    _, results = pipeline.stage([{"word": "mąki", "from": "maki"}], READ_BACK, CHECK)
    keys = "recipe, section, line, word_index, text, reason, crop"
    assert results[-1]["ok"] is False
    assert "missing recipe, section, line, word_index" in results[-1]["stdout"]
    assert keys in results[-1]["stdout"]
    assert keys in results[-1]["promotion_problems"][-1]

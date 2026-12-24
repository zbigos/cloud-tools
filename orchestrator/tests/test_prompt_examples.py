"""The JSON examples in the "b" prompts, run through the code that has to accept them."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from orchestrator import JobStore
from orchestrator.agent.runtime import AgentRuntime, ScriptedBackend
from orchestrator.agent.protocol import find_loop
from orchestrator.cookbook import synthetic
from orchestrator.cookbook.config import DriverConfig, PageResult
from orchestrator.cookbook.fixes import apply_reread_fixes
from orchestrator.cookbook.host_steps import run_prep
from orchestrator.cookbook.reviews import check_validator_coverage
from orchestrator.cookbook.staging import prepare_hook, stage_state, toolkit_dir
from orchestrator.cpu import CPUJobSpec
from orchestrator.ml import MLContext, MLJobSpec
from orchestrator.notifications import Router
from orchestrator.schema import Job
from prompt_helpers import EXPERIMENTS, actions, json_blocks, render_stage
from test_agent import FakeSandbox


def run_actions(tmp_path: Path, replies: list[dict[str, Any]], **spec: Any) -> tuple[Job, list[dict[str, Any]]]:
    """Run scripted actions through the real runtime; return the job and the tool results."""
    store = JobStore(tmp_path / "jobs.db")
    runtime = AgentRuntime(
        store, Router(store), sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents",
        backend=ScriptedBackend([json.dumps(r) for r in [*replies, {"final": "done"}]]),
        prepare=prepare_hook)
    job = store.create_job(MLJobSpec(**{"prompt": "go", "model": "m", **spec}), owner_id="operator")
    runtime.run(job.id)
    messages = store.get_ml_context(job.id).messages
    return job, [json.loads(m.content) for m in messages if m.role == "tool"]


def check_schema(value: Any, schema: dict[str, Any], root: dict[str, Any], where: str = "$") -> None:
    """The parts of JSON Schema that schema.json uses for a transcription."""
    if "$ref" in schema:
        schema = root["$defs"][schema["$ref"].rsplit("/", 1)[1]]
    if "enum" in schema:
        assert value in schema["enum"], where
    if isinstance(value, dict):
        assert set(schema.get("required", [])) <= set(value), where
        assert set(value) <= set(schema["properties"]), where
        for key, item in value.items():
            check_schema(item, schema["properties"][key], root, f"{where}.{key}")
    elif isinstance(value, list):
        assert len(value) >= schema.get("minItems", 0), where
        for i, item in enumerate(value):
            check_schema(item, schema["items"], root, f"{where}[{i}]")
    elif isinstance(schema.get("type"), str):
        assert isinstance(value, {"string": str, "boolean": bool}[schema["type"]]), where


def test_transcription_example_passes_schema_and_the_validate_tool(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    page, promotions = json_blocks(render_stage("transcribe", "b"))
    schema = json.loads((toolkit_dir() / "schema.json").read_text(encoding="utf-8"))
    check_schema(page, schema, schema)

    scan = synthetic.make_synthetic_scan(tmp_path / "synth.png")
    work = tmp_path / "work" / "synth"
    run_prep(DriverConfig(store=JobStore(tmp_path / "prep.db")), scan, work)
    state = stage_state(stage="transcribe", stem="synth", scan=scan, work_dir=work)
    crop = promotions[0]["crop"]
    files = {"out/synth.json": page, "out/synth.promotions.json": promotions}
    _, results = run_actions(tmp_path, [
        {"tool": "crop", "args": {"specs": [{"name": "line04", "line": 0}], "pad": 200}},
        {"tool": "read_image", "args": {"path": crop}},
        *({"tool": "write_file", "args": {"path": path, "content": json.dumps(data)}}
          for path, data in files.items()),
        {"tool": "read_file", "args": {"path": "out/synth.json"}},
        {"tool": "validate", "args": {"path": "out/synth.json",
                                      "promotions": "out/synth.promotions.json"}}],
        context=MLContext(state={"cookbook": state}))
    assert f"{results[0]['out_dir']}/line04.jpg" == crop
    assert results[1]["ok"], results[1]
    assert results[-1]["ok"] is True, results[-1]


def test_resolve_example_is_applied(tmp_path: Path) -> None:
    [example] = json_blocks(render_stage("resolve", "b"))
    filler: dict[str, Any] = {"text": "x", "status": "certain"}
    lines = [{"words": [dict(filler) for _ in range(5)]} for _ in range(5)]
    for r in example["resolutions"]:
        names = r.get("candidates") or ["WORD1", r["text"], "WORD3"]
        lines[r["line"]]["words"][r["word_index"]] = {
            "text": names[-1], "status": "uncertain", "candidates": names[::-1]}
    page = {"recipes": [{"sections": [{"heading": "h", "lines": lines}] * 2}]}
    (tmp_path / "t.json").write_text(json.dumps(page))
    (tmp_path / "r.json").write_text(json.dumps(example))
    proc = subprocess.run([sys.executable, "-I", str(toolkit_dir() / "apply_resolutions.py"),
                           str(tmp_path / "t.json"), str(tmp_path / "r.json")],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout
    assert "applied 2/2" in proc.stdout


def test_validator_and_reread_examples_are_accepted() -> None:
    [report] = json_blocks(render_stage("validator", "b"))
    result = PageResult(stem="synth", ok=False)
    check_validator_coverage(result, report)
    assert result.warnings == []

    fixes = json_blocks(render_stage("reread", "b"))[0]["fixes"]
    lines = [{"words": [{"text": "x", "status": "certain"} for _ in range(5)]} for _ in range(5)]
    page, errors = apply_reread_fixes({"recipes": [{"sections": [{"lines": lines}] * 2}]}, fixes)
    assert errors == []
    underlined = page["recipes"][0]["sections"][1]["lines"][0]["words"][2]
    assert underlined == {"text": "x", "status": "certain", "underlined": True}


def test_trace_review_calls_show_what_the_prompt_says(tmp_path: Path) -> None:
    target, _ = run_actions(tmp_path, [
        {"tool": "report_status", "args": {"message": f"step {i}"}} for i in range(5)],
        prompt="the task text")
    calls = actions(render_stage("trace_review", "b", target_job_id=target.id))
    _, (overview, task, turns) = run_actions(tmp_path, calls)
    assert overview["turns"] == 6 and "summary: done" in overview["trace"]
    assert "the task text" in task["trace"] and "[turn 1]" not in task["trace"]
    assert "[turn 4]" in turns["trace"] and "[turn 5]" not in turns["trace"]
    assert "the task text" not in turns["trace"]


def test_job_examples_are_valid_specs(tmp_path: Path) -> None:
    from orchestrator.agent.runtime import build_system_prompt
    texts = [build_system_prompt(variant="b")]
    texts += [(EXPERIMENTS / n / "agent_prompt_b.md").read_text(encoding="utf-8")
              for n in ("comic", "raytracer")]
    seen = set()
    for action in (a for text in texts for a in actions(text)):
        spec = action.get("args", {}).get("spec")
        if action.get("tool") == "spawn_cpu_job":
            CPUJobSpec.from_dict(spec)
        elif action.get("tool") == "spawn_ml_job":
            MLJobSpec.from_dict({**spec, "prompt": "from prompt_file"})
        seen.add(action.get("tool"))
    assert {"spawn_cpu_job", "spawn_ml_job"} <= seen


def test_child_agents_inherit_the_prompt_variant(tmp_path: Path) -> None:
    spawn = {"tool": "spawn_ml_job", "args": {"spec": {"prompt": "draw", "model": "m"}}}
    job, [result] = run_actions(tmp_path, [spawn], prompt_variant="b")
    child = JobStore(tmp_path / "jobs.db").get_job(result["job_id"])
    assert isinstance(child.spec, MLJobSpec) and child.spec.prompt_variant == "b"


def test_an_action_may_be_spread_over_lines() -> None:
    # b.md does not ask for one line: crop specs that differ only in their
    # numbers are no spiral when they are part of an action.
    specs = [{"name": f"line{i:02d}", "line": i} for i in range(6)]
    call = {"tool": "crop", "args": {"specs": specs, "pad": 200}}
    assert find_loop(json.dumps(call, indent=1)) is None

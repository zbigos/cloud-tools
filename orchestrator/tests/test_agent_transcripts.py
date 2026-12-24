"""The tools for transcription files: find_uncertain and validate."""

from __future__ import annotations

import json
from pathlib import Path

from agent_helpers import ml_job, scripted_runtime
from orchestrator.cookbook.staging import prepare_hook, stage_state
from orchestrator.ml import MLContext, MLJobSpec
from orchestrator.schema import JobStatus


def test_find_uncertain_lists_uncertain_words(tmp_path: Path) -> None:
    data = {"recipes": [{"sections": [{"heading": "Składniki", "lines": [
        {"words": [{"text": "mąki", "status": "certain"},
                   {"text": "masła", "status": "uncertain",
                    "candidates": ["masła", "mleka", "mąki"]},
                   {"text": "?", "status": "gave_up"}]}]}]}]}
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "t.json", "content": json.dumps(data)}}),
        json.dumps({"tool": "find_uncertain", "args": {"path": "t.json"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    result = [m for m in store.get_ml_context(done.id).messages
              if m.name == "find_uncertain"][0]
    assert '"text": "masła"' in result.content
    assert '"uncertain": 1' in result.content and '"gave_up": 1' in result.content


def test_validate_read_back_gate(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "t.json", "content": '{"recipes": []}'}}),
        json.dumps({"tool": "validate", "args": {"path": "t.json"}}),
        json.dumps({"tool": "read_file", "args": {"path": "t.json"}}),
        json.dumps({"tool": "validate", "args": {"path": "t.json"}}),
        json.dumps({"final": "done"}),
    ]
    # validate needs a staged toolkit; use the prepare hook.
    store, backend, runtime = scripted_runtime(tmp_path, replies, prepare=prepare_hook)
    job = store.create_job(
        MLJobSpec(prompt="check", model="glimmer-1.5",
                  context=MLContext(state={"cookbook": stage_state(
                      stage="validate", stem="synth", scan=Path("synth.png"))})),
        owner_id="operator")
    done = runtime.run(job.id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "validate"]
    assert "read-back gate" in results[0].content
    assert "missing/empty 'recipes'" in results[1].content

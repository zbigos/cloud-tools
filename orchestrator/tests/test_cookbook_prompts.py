"""The prompts of the cookbook stages can be filled in, and name only the tools a stage has."""

import pytest

from orchestrator.cookbook import prompts as prompt_lib
from orchestrator.cookbook.config import TEXT_TOOLS, TRACE_REVIEW_TOOLS, TRANSCRIPTION_TOOLS


def test_prompts_render_without_leftover_placeholders() -> None:
    text = prompt_lib.render_prompt(
        "transcribe", stem="synth", work_dir="/workspace/work/synth",
        out="/workspace/out/synth.json",
        promotions="/workspace/out/synth.promotions.json",
        tools=prompt_lib.render_tool_list(TRANSCRIPTION_TOOLS))
    assert "/workspace/work/synth" in text and "/workspace/out/synth.json" in text
    assert "crop" in text and "validate" in text
    assert "python3 -I" not in text  # structured tools, no shell
    with pytest.raises(KeyError):
        prompt_lib.render_prompt("transcribe", stem="synth")


def test_resolve_and_validator_prompts_render() -> None:
    resolve = prompt_lib.render_prompt(
        "resolve", transcript="/workspace/out/synth.json",
        out="/workspace/out/synth.resolutions.json",
        tools=prompt_lib.render_tool_list(TEXT_TOOLS))
    assert "Do NOT open any image files" in resolve
    assert "find_uncertain" in resolve
    assert "exec" not in prompt_lib.render_tool_list(TEXT_TOOLS)
    validator = prompt_lib.render_prompt(
        "validator", stem="synth", work_dir="/workspace/work/synth",
        transcript="/workspace/out/synth-resolved.json",
        out="/workspace/out/synth-resolved.validator.json",
        tools=prompt_lib.render_tool_list(TRANSCRIPTION_TOOLS))
    assert "accept" in validator and "revise" in validator
    assert "coverage" in validator
    reread = prompt_lib.render_prompt(
        "reread", stem="synth", work_dir="/workspace/work/synth",
        transcript="/workspace/out/synth-resolved.json",
        issues="/workspace/out/synth-issues.json", out="/workspace/out/synth-reread.json",
        tools=prompt_lib.render_tool_list(TRANSCRIPTION_TOOLS))
    assert "crops" in reread.lower() or "crop" in reread
    review = prompt_lib.render_prompt(
        "trace_review", target_job_id="abc", stage="transcribe", stem="synth",
        out="/workspace/out/synth-transcribe-trace-review.md",
        tools=prompt_lib.render_tool_list(TRACE_REVIEW_TOOLS))
    assert "read_trace" in review and "abc" in review

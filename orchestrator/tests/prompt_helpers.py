"""Shared by the prompt tests: render every variant "b" text and pull out its JSON."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from orchestrator.cookbook import config
from orchestrator.cookbook import prompts as prompt_lib

EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
STAGE_TOOLS: dict[str, tuple[str, ...]] = {
    "transcribe": config.TRANSCRIPTION_TOOLS, "validator": config.TRANSCRIPTION_TOOLS,
    "reread": config.TRANSCRIPTION_TOOLS, "resolve": config.TEXT_TOOLS,
    "trace_review": config.TRACE_REVIEW_TOOLS}


def render_stage(name: str, variant: str, stem: str = "synth", **extra: str) -> str:
    """A stage prompt filled in the way the driver does it."""
    out = prompt_lib.workspace_path("out", variant)
    subs = {"stem": stem, "work_dir": prompt_lib.workspace_path(f"work/{stem}", variant),
            "out": f"{out}/{stem}.json", "promotions": f"{out}/{stem}.promotions.json",
            "transcript": f"{out}/{stem}-resolved.json", "issues": f"{out}/{stem}-issues.json",
            "target_job_id": "abc", "stage": "transcribe",
            "tools": prompt_lib.render_tool_list(STAGE_TOOLS[name], variant), **extra}
    used = prompt_lib.placeholders(prompt_lib.load_prompt(name, variant))
    return prompt_lib.render_prompt(name, variant, **{k: v for k, v in subs.items() if k in used})


def json_blocks(text: str) -> list[Any]:
    """Every ```json block, parsed."""
    return [json.loads(block) for block in re.findall(r"```json\n(.*?)```", text, re.DOTALL)]


def actions(text: str) -> list[dict[str, Any]]:
    """Every action shown on a line of its own, parsed."""
    lines = (line.strip() for line in text.splitlines())
    return [json.loads(line) for line in lines if line.startswith(('{"tool"', '{"final"'))]

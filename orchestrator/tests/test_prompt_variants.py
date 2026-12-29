"""Static checks on the prompt variants: A is untouched, B matches the runtime's tools."""

from __future__ import annotations

import hashlib
import re

import pytest

from orchestrator.agent import build_system_prompt, system_prompts
from orchestrator.agent.loops import detect_fuzzy_loop, detect_loop
from orchestrator.agent.tools.registry import TOOL_NAMES
from orchestrator.cookbook import prompts as prompt_lib
from orchestrator.ml import MLJobSpec
from prompt_helpers import EXPERIMENTS, STAGE_TOOLS, actions, json_blocks, render_stage

ORIGINALS = {
    "reread": "7763ab70e88fe5ea591ae7624c51a298287561894069e81ae6d4320f34ffa25e",
    "resolve": "1c4fe1391f6f862504e2ea6ed1f1ccfe26e1af7f729a9be64376b638b7e1e8f6",
    "trace_review": "70b429ff11d40089523f4a40b873d73f38524867317c4c7c2dbc1f7d02be2243",
    "transcribe": "8bc4b115f20835a4bc5feb8907e68f60217c594dd745de2c92c56ca632c2f434",
    "validator": "adcf3cc90b3b437a991ca76c81ef52fd89eb08f381a9f4dc67f244e650b56cdd"}
ORIGINAL_EXPERIMENTS = {
    "comic": "b94fa8d046545941445d56a88ee2f1c7f81799cf615cb3fce4e66cb3dd928d84",
    "raytracer": "48ec8a5143ed7c89beb422ea0d717257927cf8189c363ecfeb0088960b7eeec5"}
# Without the spawn tools, whose docs follow changes to spawning.
NO_SPAWN = tuple(t for t in TOOL_NAMES if t not in ("spawn_cpu_job", "spawn_ml_job", "job_status"))
ORIGINAL_SYSTEM = "85e29e06747cd42dd4147bc15f2e847f027b5b91285c75c47061fb1cc6e98b9e"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def b_texts() -> dict[str, str]:
    texts = {name: render_stage(name, "b") for name in STAGE_TOOLS}
    texts |= {name: (EXPERIMENTS / name / "agent_prompt_b.md").read_text(encoding="utf-8")
              for name in ORIGINAL_EXPERIMENTS}
    return texts | {"system": build_system_prompt(variant="b")}


def test_originals_are_unchanged() -> None:
    for name, digest in ORIGINALS.items():
        assert sha((prompt_lib.PROMPT_DIR / f"{name}_prompt.md").read_bytes()) == digest, name
    for name, digest in ORIGINAL_EXPERIMENTS.items():
        assert sha((EXPERIMENTS / name / "agent_prompt.md").read_bytes()) == digest, name
    assert sha(build_system_prompt(NO_SPAWN).encode()) == ORIGINAL_SYSTEM


@pytest.mark.parametrize("variant", ["a", "b"])
@pytest.mark.parametrize("name", STAGE_TOOLS)
def test_stage_prompts_render_completely(name: str, variant: str) -> None:
    assert prompt_lib.placeholders(render_stage(name, variant)) == set()


@pytest.mark.parametrize("name", STAGE_TOOLS)
def test_variants_use_the_same_placeholders(name: str) -> None:
    a, b = (prompt_lib.placeholders(prompt_lib.load_prompt(name, v)) for v in "ab")
    assert a == b


def test_unfilled_placeholder_inside_json_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prompt_lib, "load_prompt", lambda name, variant: '{"path": "{out}"}')
    with pytest.raises(KeyError, match="out"):
        prompt_lib.render_prompt("transcribe", "b")


@pytest.mark.parametrize("name", STAGE_TOOLS)
def test_b_mentions_only_tools_the_stage_has(name: str) -> None:
    text = render_stage(name, "b")
    named = set(re.findall(r"`(\w+)`", text)) & set(TOOL_NAMES)
    named |= {action["tool"] for action in actions(text)}
    assert named <= set(STAGE_TOOLS[name])
    assert f"Tools for this job: {', '.join(STAGE_TOOLS[name])}." in text


def test_b_system_prompt_documents_exactly_the_allowed_tools() -> None:
    assert set(system_prompts.tool_docs("b")) == set(TOOL_NAMES)
    text = build_system_prompt(("read_file", "ml_job"), variant="b")
    assert {a["tool"] for a in actions(text) if "tool" in a} == {"read_file", "spawn_ml_job"}
    for name, doc in system_prompts.tool_docs("b").items():
        assert {a["tool"] for a in actions(doc)} == {name}
    small = build_system_prompt(("read_image",), max_trajectory_attachments=4, variant="b")
    assert "at most 4 images" in small and "{pool}" not in small


def test_b_examples_are_valid_json_and_relative() -> None:
    for name, text in b_texts().items():
        assert json_blocks(text) or actions(text), name
        assert "/workspace" not in text, name  # relative paths are shorter and always work


def test_b_texts_do_not_trip_the_loop_detector() -> None:
    # A model that quotes its instructions must not have the reply discarded.
    for name, text in b_texts().items():
        assert detect_loop(text) is None, name
        assert detect_fuzzy_loop(text) is None, name


def test_prompt_variant_round_trips_and_defaults_to_a() -> None:
    spec = MLJobSpec(prompt="go", model="m", prompt_variant="b")
    assert MLJobSpec.from_json(spec.to_json()) == spec
    stored = MLJobSpec(prompt="go", model="m").to_dict()
    del stored["prompt_variant"]  # a spec from before the field existed
    assert MLJobSpec.from_dict(stored).prompt_variant == "a"
    with pytest.raises(ValueError, match="prompt_variant"):
        MLJobSpec(prompt="go", model="m", prompt_variant="../b")

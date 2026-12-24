"""Comparing two runs: text, accuracy against a known page, and cost."""

from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from orchestrator import JobStore
from orchestrator.agent import run_totals
from orchestrator.agent.backends import BackendReply
from orchestrator.agent.runtime import AgentRuntime
from orchestrator.cookbook import synthetic
from orchestrator.cookbook.cli import main
from orchestrator.cookbook import eval_runs
from orchestrator.ml import ChatMessage, MLContext, MLJobSpec
from orchestrator.notifications import Router
from prompt_helpers import EXPERIMENTS
from agent_helpers import FakeSandbox


def words(page: dict[str, Any], section: int, line: int) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = page["recipes"][0]["sections"][section]["lines"][line]["words"]
    return found


def test_perfect_run_scores_full_marks() -> None:
    truth = synthetic.truth(1)
    score = eval_runs.score(truth, truth)
    assert score.correct == score.truth_words == score.certain == score.certain_correct > 30
    assert score.underlines == score.underlines_found == 3


def test_score_separates_certain_mistakes_from_honest_doubt() -> None:
    truth = synthetic.truth(1)
    run = copy.deepcopy(truth)
    words(run, 1, 0)[1]["text"] = "wrocławskiej"  # "corrected" spelling, marked certain
    words(run, 1, 1)[0].update(text="curku", status="uncertain")
    words(run, 1, 2).append({"text": "extra", "status": "certain"})
    score = eval_runs.score(run, truth)
    assert score.truth_words - score.correct == 2
    assert score.certain - score.certain_correct == 2
    assert {w.text for _, w in score.wrong_certain if w} == {"wrocławskiej", "extra"}


def test_missing_word_does_not_shift_the_rest() -> None:
    truth = synthetic.truth(1)
    run = copy.deepcopy(truth)
    del words(run, 1, 0)[0]
    result = eval_runs.compare(truth, run)
    assert len(result.differing) == 1 and result.same_text == result.total - 1


def test_heading_transcribed_as_a_word_is_not_a_mistake() -> None:
    truth = synthetic.truth(1)
    run = copy.deepcopy(truth)
    run["recipes"][0]["sections"][1]["lines"].insert(
        0, {"words": [{"text": "Składniki", "status": "certain"}]})
    assert eval_runs.score(run, truth).wrong_certain == []


class CountingBackend:
    """Replies in order and reports 100 prompt and 10 completion tokens a turn."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = replies

    def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                 job_id: str | None = None) -> BackendReply:
        return BackendReply(self.replies.pop(0), prompt_tokens=100, completion_tokens=10)


def run_job(tmp_path: Path, replies: list[str], variant: str = "a") -> str:
    store = JobStore(tmp_path / "jobs.db")
    job = store.create_job(MLJobSpec(prompt="go", model="m", prompt_variant=variant), owner_id="o")
    AgentRuntime(store, Router(store), backend=CountingBackend(replies), sandbox_factory=FakeSandbox,
                 agents_root=tmp_path / "agents").run(job.id)
    return job.id


def test_totals_cover_every_turn_and_mishap(tmp_path: Path) -> None:
    status = [json.dumps({"tool": "report_status", "args": {"message": f"m{i}"}}) for i in range(60)]
    job_id = run_job(tmp_path, [
        *status, "no action here", "round and round " * 8,
        json.dumps({"tool": "read_file", "args": {"path": "missing.txt"}}), '{"final": "done"}'])
    store = JobStore(tmp_path / "jobs.db")
    stats = run_totals.summarize(store.get_job(job_id), store.get_ml_context(job_id))
    # The trace holds only the last 50 turns; the totals hold all 64.
    assert (stats["turns"], stats["prompt_tokens"], stats["completion_tokens"]) == (64, 6400, 640)
    assert (stats["parse_failures"], stats["loop_discards"], stats["tool_errors"]) == (1, 1, 1)
    assert not stats["partial"]


def test_older_job_falls_back_to_its_trace_and_says_so(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    job = store.create_job(MLJobSpec(prompt="go", model="m"), owner_id="o")
    trace = [{"turn": 11, "prompt_tokens": 5}, {"turn": 12, "prompt_tokens": 7}]
    stats = run_totals.summarize(job, MLContext(state={"trace": trace}))
    assert stats["turns"] == 2 and stats["prompt_tokens"] == 12 and stats["partial"]


def test_compare_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    truth = synthetic.write_truth(tmp_path / "page.png")
    page = json.loads(truth.read_text(encoding="utf-8"))
    (tmp_path / "a.json").write_text(json.dumps(page))
    words(page, 1, 0)[0].update(text="maki", status="certain")
    (tmp_path / "b.json").write_text(json.dumps(page))
    jobs = [run_job(tmp_path, ['{"final": "x"}'], variant) for variant in "ab"]
    assert main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"),
                 "--truth", str(truth), "--jobs", *jobs, "--db", str(tmp_path / "jobs.db")]) == 0
    out = capsys.readouterr().out
    assert "B is certain but wrong" in out and "'maki'" in out and "A is certain but wrong" not in out
    assert "not accuracy" in out and "disagreements: 1" in out and "prompt tokens" in out


def test_compare_command_explains_missing_input(tmp_path: Path) -> None:
    for args in ([], ["one.json"], ["a.json", "b.json"], ["--truth", "t.json", "--jobs", "x", "y"]):
        with pytest.raises(SystemExit):
            main(["compare", *args, "--db", str(tmp_path / "jobs.db")])


@pytest.mark.parametrize("name", ["comic", "raytracer"])
def test_experiments_submit_either_variant(name: str, tmp_path: Path) -> None:
    submit = runpy.run_path(str(EXPERIMENTS / name / "submit_agent.py"))["main"]
    db = tmp_path / "jobs.db"
    assert submit(["--db", str(db)]) == 0
    assert submit(["--db", str(db), "--prompts", "b"]) == 0
    a, b = JobStore(db).list_jobs()
    assert isinstance(a.spec, MLJobSpec) and isinstance(b.spec, MLJobSpec)
    assert (a.spec.prompt_variant, b.spec.prompt_variant) == ("a", "b")
    assert a.spec.prompt == (EXPERIMENTS / name / "agent_prompt.md").read_text(encoding="utf-8")
    assert b.spec.prompt == (EXPERIMENTS / name / "agent_prompt_b.md").read_text(encoding="utf-8")

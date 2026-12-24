"""The cookbook driver: a page through every stage, with an agent that replays canned replies."""

import json
import re
from pathlib import Path

import pytest
from agent_helpers import PlainSandbox
from cookbook_helpers import needs_pil

from orchestrator import ChatMessage, JobStore
from orchestrator.agent import AgentRuntime
from orchestrator.agent.backends import BackendReply
from orchestrator.cookbook import synthetic
from orchestrator.cookbook.config import DriverConfig, PageResult
from orchestrator.cookbook.driver import run_page, run_pages
from orchestrator.cookbook.reviews import check_validator_coverage
from orchestrator.cookbook.staging import prepare_hook
from orchestrator.notifications import Router


def test_run_pages_rejects_parallel_over_three(tmp_path: Path) -> None:
    cfg = DriverConfig(store=JobStore(tmp_path / "jobs.db"))
    with pytest.raises(ValueError):
        run_pages(cfg, [tmp_path / "x.png"], parallel=4)


def test_check_validator_coverage() -> None:
    result = PageResult(stem="synth", ok=False)
    check_validator_coverage(result, {
        "verdict": "accept",
        "stats_checked": {"certain_spot_checked": 33},
        "coverage": [{"recipe": 0, "section": 0, "line": 0, "words_checked": 5}]})
    assert result.warnings and "over-claims" in result.warnings[0]
    result = PageResult(stem="synth", ok=False)
    check_validator_coverage(result, {
        "verdict": "accept",
        "stats_checked": {"certain_spot_checked": 5},
        "coverage": [{"recipe": 0, "section": 0, "line": 0, "words_checked": 5}]})
    assert result.warnings == []


class _StageBackend:
    """Replies by stage, detected from the seeded user prompt, turn by turn."""

    def __init__(self) -> None:
        self.calls: list[list[ChatMessage]] = []
        self._turns: dict[str, int] = {}

    def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                 job_id: str | None = None) -> BackendReply:
        self.calls.append(list(messages))
        turn = self._turns.get(job_id or "", 0)
        self._turns[job_id or ""] = turn + 1
        prompt = messages[1].content if len(messages) > 1 else ""
        return BackendReply(content=self._reply_for(prompt, turn))

    def _reply_for(self, prompt: str, turn: int) -> str:
        if "You are reviewing the trace" in prompt:  # trace review
            if turn == 0:
                target = re.search(r'"job_id": "([0-9a-f]+)"', prompt)
                return json.dumps({"tool": "read_trace",
                                   "args": {"job_id": target.group(1) if target else "none",
                                            "format": "text"}})
            if turn == 1:
                out_match = re.search(r'out/synth-[a-z]+-trace-review\.md', prompt)
                return json.dumps({"tool": "write_file", "args": {
                    "path": out_match.group(0) if out_match else "out/review.md",
                    "content": "# trace review\nno confusion seen\n"}})
            return json.dumps({"final": "reviewed"})
        if "reviewing a transcription" in prompt:  # resolve
            if turn == 0:
                return json.dumps({"tool": "write_file", "args": {
                    "path": "out/synth.resolutions.json",
                    "content": json.dumps({"resolutions": [], "contradictions": []})}})
            return json.dumps({"final": "resolved"})
        if "independently validating" in prompt:  # validator
            if turn == 0:
                return json.dumps({"tool": "write_file", "args": {
                    "path": "out/synth-resolved.validator.json",
                    "content": json.dumps({"verdict": "accept",
                                           "stats_checked": {"uncertain": 0, "gave_up": 0,
                                                             "certain_spot_checked": 1},
                                           "issues": []})}})
            return json.dumps({"final": "validated"})
        # transcription
        if turn == 0:
            transcription = {"recipes": [{"title": "Pączki:", "sections": [
                {"heading": "Tytuł",
                 "lines": [{"words": [{"text": "Pączki:", "status": "certain"}]}]},
                {"heading": "Składniki",
                 "lines": [{"words": [{"text": "mąki", "status": "certain"},
                                      {"text": "500", "status": "certain"}]}]},
            ]}], "page_id": "synth"}
            return json.dumps({"tool": "write_file", "args": {
                "path": "out/synth.json",
                "content": json.dumps(transcription, ensure_ascii=False)}})
        if turn == 1:
            return json.dumps({"tool": "write_file", "args": {
                "path": "out/synth.promotions.json",
                "content": json.dumps({"promotions": []})}})
        return json.dumps({"final": "transcribed"})


@needs_pil
def test_driver_runs_synthetic_page_end_to_end(tmp_path: Path) -> None:
    scan = synthetic.make_synthetic_scan(tmp_path / "synth.png", variant=1)
    store = JobStore(tmp_path / "jobs.db")
    runtime = AgentRuntime(
        store, Router(store), backend=_StageBackend(),
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=PlainSandbox, agents_root=tmp_path / "agents",
        prepare=prepare_hook)
    cfg = DriverConfig(
        store=store, agents_root=tmp_path / "agents", work_root=tmp_path / "work",
        transcripts_dir=tmp_path / "transcripts", pages_dir=tmp_path / "pages",
        reviews_dir=tmp_path / "reviews", skip_build=True,
        waiter=lambda s, jid: runtime.run(jid))
    result = run_page(cfg, scan)
    assert result.ok, result.error
    assert result.verdict == "accept"
    assert (tmp_path / "transcripts" / "synth-final.json").is_file()
    assert (tmp_path / "transcripts" / "synth-fixlog.json").is_file()
    assert (tmp_path / "reviews" / "synth-transcribe-trace-review.md").is_file()
    assert (tmp_path / "reviews" / "synth-validate-trace-review.md").is_file()

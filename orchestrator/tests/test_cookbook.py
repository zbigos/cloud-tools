import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from orchestrator import JobStore
from orchestrator.agent.runtime import AgentRuntime, ScriptedBackend
from orchestrator.cookbook import prompts as prompt_lib
from orchestrator.cookbook import synthetic
from orchestrator.cookbook.driver import (
    DriverConfig, apply_reread_fixes, run_page, run_prep)
from orchestrator.cookbook.staging import prepare_hook, stage_state, toolkit_dir
from orchestrator.ml import ChatMessage, MLContext, MLJobSpec
from orchestrator.notifications import Router
from orchestrator.schema import JobStatus
from test_agent import FakeSandbox


def _has_pil() -> bool:
    try:
        import PIL  # noqa: F401
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


needs_pil = pytest.mark.skipif(not _has_pil(), reason="PIL+numpy needed")


# --------------------------------------------------------------- prompts --
def test_prompts_render_without_leftover_placeholders():
    from orchestrator.cookbook.driver import TRANSCRIPTION_TOOLS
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


def test_resolve_and_validator_prompts_render():
    from orchestrator.cookbook.driver import (
        TEXT_TOOLS, TRANSCRIPTION_TOOLS, TRACE_REVIEW_TOOLS)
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


def test_chat_message_images_round_trip(tmp_path):
    msg = ChatMessage("user", "[image: band_00.jpg]",
                      images=({"path": "band_00.jpg", "media_type": "image/jpeg"},))
    assert ChatMessage.from_dict(msg.to_dict()) == msg
    assert ChatMessage.from_dict({"role": "user", "content": "hi"}).images == ()
    with pytest.raises(ValueError):
        ChatMessage("user", "hi", images=({"media_type": "image/jpeg"},))


# -------------------------------------------------------------- staging --
def test_prepare_hook_stages_and_returns_context(tmp_path):
    work = tmp_path / "work" / "synth"
    work.mkdir(parents=True)
    (work / "meta.json").write_text('{"deskew_deg": 0.0, "bands": []}')
    scan = tmp_path / "synth.png"
    scan.write_bytes(b"\x89PNG")
    store = JobStore(tmp_path / "jobs.db")
    job = store.create_job(
        MLJobSpec(prompt="go", model="glimmer-1.5",
                  context=MLContext(state={"cookbook": stage_state(
                      stage="transcribe", stem="synth", scan=scan, work_dir=work,
                      inputs={"out/x.json": Path(__file__)})})), owner_id="operator")
    ctx = prepare_hook(job, tmp_path / "agents" / job.id / "workspace")
    assert ctx is not None
    assert ctx.toolkit == toolkit_dir() and ctx.scan == scan and ctx.stem == "synth"
    assert (tmp_path / "agents" / job.id / "workspace" / "work" / "synth"
            / "meta.json").is_file()


def test_run_pages_rejects_parallel_over_three(tmp_path):
    from orchestrator.cookbook.driver import run_pages
    cfg = DriverConfig(store=JobStore(tmp_path / "jobs.db"))
    with pytest.raises(ValueError):
        run_pages(cfg, [tmp_path / "x.png"], parallel=4)


def test_prepare_hook_ignores_non_cookbook_jobs(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    job = store.create_job(MLJobSpec(prompt="go", model="glimmer-1.5"),
                           owner_id="operator")
    assert prepare_hook(job, tmp_path / "ws") is None


# ------------------------------------------------------------ reread fixes --
def test_apply_reread_fixes():
    data = {"recipes": [{"sections": [{"lines": [{"words": [
        {"text": "blada", "status": "certain"},
        {"text": "masła", "status": "uncertain",
         "candidates": ["masła", "mleka", "mąki"]},
        {"text": "?", "status": "gave_up"}]}]}]}]}
    fixed, errors = apply_reread_fixes(data, [
        {"recipe": 0, "section": 0, "line": 0, "word_index": 0,
         "text": "dużo", "status": "certain"},
        {"recipe": 0, "section": 0, "line": 0, "word_index": 1,
         "text": "mleka", "status": "uncertain",
         "candidates": ["mleka", "masła", "mąki"]},
        {"recipe": 0, "section": 0, "line": 0, "word_index": 2,
         "text": "x", "status": "bogus"},
        {"recipe": 9, "section": 0, "line": 0, "word_index": 0,
         "text": "y", "status": "certain"},
    ])
    assert errors and len(errors) == 2
    words = fixed["recipes"][0]["sections"][0]["lines"][0]["words"]
    assert words[0] == {"text": "dużo", "status": "certain"}
    assert words[1]["status"] == "uncertain" and words[1]["text"] == "mleka"
    assert "candidates" not in words[2] or words[2]["status"] == "gave_up"


# ------------------------------------------------------------------ prep --
# prep takes over a second, so tests that only read its output share one run
# (and, under xdist, one worker).
prep_group = pytest.mark.xdist_group("cookbook_prep")


@pytest.fixture(scope="module")
def _prep_once(tmp_path_factory):
    root = tmp_path_factory.mktemp("prep")
    scan = synthetic.make_synthetic_scan(root / "synth.png", variant=1)
    cfg = DriverConfig(store=JobStore(root / "jobs.db"), work_root=root / "work")
    return root, run_prep(cfg, scan, root / "work" / "synth")


@pytest.fixture
def prepped_page(_prep_once, tmp_path):
    """(scan path, meta) with a private copy of the prep output in tmp_path."""
    root, meta = _prep_once
    shutil.copytree(root / "work", tmp_path / "work")
    shutil.copy2(root / "synth.png", tmp_path / "synth.png")
    return tmp_path / "synth.png", meta


@needs_pil
@prep_group
def test_run_prep_on_synthetic_scan(tmp_path, prepped_page):
    _, meta = prepped_page
    assert meta["bands"], "prep produced no bands"
    assert (tmp_path / "work" / "synth" / "page.jpg").is_file()
    assert (tmp_path / "work" / "synth" / "bands_view").is_dir()


# ------------------------------------------------------ structured tools --
class _RecordingBackend(ScriptedBackend):
    pass


def _runtime(tmp_path, replies, *, prepare=None, tool_python=None):
    store = JobStore(tmp_path / "jobs.db")
    backend = ScriptedBackend(replies)
    runtime = AgentRuntime(
        store, Router(store), backend=backend,
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents",
        prepare=prepare, tool_python=tool_python)
    return store, backend, runtime


def test_read_image_attaches_wire_data_uri(tmp_path):
    (tmp_path / "agents").mkdir()
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "band.jpg", "content": "not-a-real-jpeg"}}),
        json.dumps({"tool": "read_image", "args": {"path": "band.jpg"}}),
        json.dumps({"final": "saw it"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    job = store.create_job(MLJobSpec(prompt="look", model="glimmer-1.5"),
                           owner_id="operator")
    # read_image needs a real image file; write one with PIL if available,
    # else the tool errors and the run still finishes (error path covered).
    if _has_pil():
        from PIL import Image
        ws = tmp_path / "agents" / job.id / "workspace"
        ws.mkdir(parents=True)
        Image.new("RGB", (8, 8), (200, 180, 140)).save(ws / "band.jpg")
    done = runtime.run(job.id)
    assert done.status is JobStatus.SUCCEEDED
    ctx = store.get_ml_context(job.id)
    image_msgs = [m for m in ctx.messages if m.images]
    if _has_pil():
        assert image_msgs and image_msgs[0].images[0]["path"] == "band.jpg"
        # the next backend call (after read_image appended the image)
        # sees the wire form
        wire = [m for m in backend.calls[2] if m.images][0]
        assert wire.images[0]["url"].startswith("data:image/jpeg;base64,")


def test_validate_tool_reports_structural_errors(tmp_path):
    replies = [
        json.dumps({"tool": "write_file", "args": {
            "path": "bad.json",
            "content": json.dumps({"recipes": [{"sections": [{"heading": "Tytuł",
                "lines": [{"words": [{"text": "x", "status": "uncertain",
                                      "candidates": ["x"]}]}]}]}]})}}),
        # Read-back gate: validate refuses until the file is read after
        # the last write, so the agent must read it first.
        json.dumps({"tool": "read_file", "args": {"path": "bad.json"}}),
        json.dumps({"tool": "validate", "args": {"path": "bad.json"}}),
        json.dumps({"final": "checked"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies, prepare=prepare_hook)
    job = store.create_job(
        MLJobSpec(prompt="check", model="glimmer-1.5",
                  context=MLContext(state={"cookbook": stage_state(
                      stage="validate", stem="synth", scan=Path("synth.png"))})),
        owner_id="operator")
    done = runtime.run(job.id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(job.id).messages if m.name == "validate"]
    assert results and "exactly 3" in results[0].content and "ok\": false" in results[0].content


@needs_pil
@prep_group
def test_run_prep_emits_line_geometry(tmp_path, prepped_page):
    _, meta = prepped_page
    lines = meta.get("lines")
    assert lines, "prep should detect per-line geometry in meta.json"
    assert all(ln["y0"] < ln["y1"] and ln["x0"] < ln["x1"] for ln in lines)
    assert all(0 <= ln["band"] < len(meta["bands"]) for ln in lines)


@needs_pil
@prep_group
def test_crop_line_and_band_specs(tmp_path, prepped_page):
    scan, _ = prepped_page
    replies = [
        json.dumps({"tool": "crop", "args": {"line": 0, "name": "line00",
                                             "pad": 20}}),
        json.dumps({"tool": "crop", "args": {"specs": [
            {"name": "band00", "band": 0},
            {"name": "line01", "line": 1}], "pad": 20}}),
        json.dumps({"final": "cropped by line/band"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies, prepare=prepare_hook)
    job = store.create_job(
        MLJobSpec(prompt="crop by line", model="glimmer-1.5",
                  context=MLContext(state={"cookbook": stage_state(
                      stage="transcribe", stem="synth", scan=scan,
                      work_dir=tmp_path / "work" / "synth")})), owner_id="operator")
    done = runtime.run(job.id)
    assert done.status is JobStatus.SUCCEEDED
    crops = tmp_path / "agents" / job.id / "workspace" / "work" / "synth" / "crops"
    assert (crops / "line00.jpg").is_file() and (crops / "band00.jpg").is_file()
    assert (crops / "line01.jpg").is_file()
    manifest = json.loads((crops / "manifest.json").read_text())
    assert all("bands_overlapped" in entry for entry in manifest)
    assert manifest[0]["bands_overlapped"]  # line 0 overlaps some band


def test_validate_promotions_flag(tmp_path):
    data = {"recipes": [{"sections": [{"heading": "Tytuł", "lines": [
        {"words": [{"text": "Pączki:", "status": "certain"}]}]}]}]}
    (tmp_path / "t.json").write_text(json.dumps(data))
    good = [{"recipe": 0, "section": 0, "line": 0, "word_index": 0,
             "text": "Pączki:", "reason": "crop shows it", "crop": "crops/line00.jpg"}]
    bad = [{"recipe": 0, "section": 0, "line": 0, "word_index": 9,
            "text": "nope", "reason": "", "crop": ""}]
    validate = toolkit_dir() / "validate.py"
    for entries, expect_ok in ((good, True), (bad, False)):
        (tmp_path / "p.json").write_text(json.dumps(entries))
        proc = subprocess.run(
            [sys.executable, "-I", str(validate), str(tmp_path / "t.json"),
             "--promotions", str(tmp_path / "p.json")],
            capture_output=True, text=True)
        assert (proc.returncode == 0) == expect_ok, proc.stdout
    assert "PROMOTION LOG ERRORS" in subprocess.run(
        [sys.executable, "-I", str(validate), str(tmp_path / "t.json"),
         "--promotions", str(tmp_path / "p.json")],
        capture_output=True, text=True).stdout


def test_check_validator_coverage(tmp_path):
    from orchestrator.cookbook.driver import PageResult, _check_validator_coverage
    result = PageResult(stem="synth", ok=False)
    _check_validator_coverage(result, {
        "verdict": "accept",
        "stats_checked": {"certain_spot_checked": 33},
        "coverage": [{"recipe": 0, "section": 0, "line": 0, "words_checked": 5}]})
    assert result.warnings and "over-claims" in result.warnings[0]
    result = PageResult(stem="synth", ok=False)
    _check_validator_coverage(result, {
        "verdict": "accept",
        "stats_checked": {"certain_spot_checked": 5},
        "coverage": [{"recipe": 0, "section": 0, "line": 0, "words_checked": 5}]})
    assert result.warnings == []


@needs_pil
@prep_group
def test_crop_and_make_view_tools(tmp_path, prepped_page):
    scan, _ = prepped_page
    replies = [
        json.dumps({"tool": "crop", "args": {"band": 0, "name": "band00", "pad": 20}}),
        json.dumps({"tool": "make_view",
                    "args": {"path": "work/synth/crops/band00.jpg", "kind": "binarize"}}),
        json.dumps({"final": "cropped"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies, prepare=prepare_hook)
    job = store.create_job(
        MLJobSpec(prompt="crop it", model="glimmer-1.5",
                  context=MLContext(state={"cookbook": stage_state(
                      stage="transcribe", stem="synth", scan=scan,
                      work_dir=tmp_path / "work" / "synth")})), owner_id="operator")
    done = runtime.run(job.id)
    assert done.status is JobStatus.SUCCEEDED
    ws = tmp_path / "agents" / job.id / "workspace"
    assert (ws / "work" / "synth" / "crops" / "band00.jpg").is_file()
    assert (ws / "work" / "synth" / "crops" / "band00.binarize.jpg").is_file()


def test_read_trace_reads_database_only(tmp_path):
    # First job completes with a distinctive action; second reads its trace.
    replies = [
        json.dumps({"tool": "report_status",
                    "args": {"message": "first job marker", "progress_pct": 50}}),
        json.dumps({"final": "first done"}),
        json.dumps({"tool": "read_trace",
                    "args": {"job_id": "__TARGET__", "format": "text"}}),
        json.dumps({"final": "reviewed"}),
    ]
    store, backend, runtime = _runtime(tmp_path, replies)
    first = store.create_job(MLJobSpec(prompt="first", model="glimmer-1.5"),
                             owner_id="operator")
    assert runtime.run(first.id).status is JobStatus.SUCCEEDED
    replies[2] = replies[2].replace("__TARGET__", first.id)
    second = store.create_job(MLJobSpec(prompt="review", model="glimmer-1.5"),
                              owner_id="operator")
    done = runtime.run(second.id)
    assert done.status is JobStatus.SUCCEEDED
    trace_file = tmp_path / "agents" / second.id / "workspace" / "traces" / f"{first.id}.txt"
    assert trace_file.is_file()
    assert "first job marker" in trace_file.read_text()
    results = [m for m in store.get_ml_context(second.id).messages if m.name == "read_trace"]
    assert results and "first done" in results[0].content


# ------------------------------------------------------- driver end-to-end --
class _StageBackend:
    """Replies by stage, detected from the seeded user prompt, turn by turn."""

    def __init__(self):
        self.calls = []
        self._turns: dict[str, int] = {}

    def complete(self, messages, *, model=None, job_id=None):
        from orchestrator.agent.runtime import BackendReply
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
def test_driver_runs_synthetic_page_end_to_end(tmp_path):
    scan = synthetic.make_synthetic_scan(tmp_path / "synth.png", variant=1)
    store = JobStore(tmp_path / "jobs.db")
    runtime = AgentRuntime(
        store, Router(store), backend=_StageBackend(),
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=FakeSandbox, agents_root=tmp_path / "agents",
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

"""The structured tools of a stage job, run by a scripted agent on a prepared page."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from agent_helpers import PlainSandbox, Prepare
from cookbook_helpers import has_pil, needs_pil

from orchestrator import JobStore
from orchestrator.agent import AgentRuntime, ScriptedBackend
from orchestrator.cookbook import synthetic
from orchestrator.cookbook.config import DriverConfig
from orchestrator.cookbook.host_steps import run_prep
from orchestrator.cookbook.staging import prepare_hook, stage_state, toolkit_dir
from orchestrator.ml import MLContext, MLJobSpec
from orchestrator.notifications import Router
from orchestrator.schema import JobStatus

# prep takes over a second, so tests that only read its output share one run
# (and, under xdist, one worker).
prep_group = pytest.mark.xdist_group("cookbook_prep")
Prepped = tuple[Path, dict[str, Any]]


@pytest.fixture(scope="module")
def _prep_once(tmp_path_factory: pytest.TempPathFactory) -> Prepped:
    root = tmp_path_factory.mktemp("prep")
    scan = synthetic.make_synthetic_scan(root / "synth.png", variant=1)
    cfg = DriverConfig(store=JobStore(root / "jobs.db"), work_root=root / "work")
    return root, run_prep(cfg, scan, root / "work" / "synth")


@pytest.fixture
def prepped_page(_prep_once: Prepped, tmp_path: Path) -> Prepped:
    """(scan path, meta) with a private copy of the prep output in tmp_path."""
    root, meta = _prep_once
    shutil.copytree(root / "work", tmp_path / "work")
    shutil.copy2(root / "synth.png", tmp_path / "synth.png")
    return tmp_path / "synth.png", meta


@needs_pil
@prep_group
def test_run_prep_on_synthetic_scan(tmp_path: Path, prepped_page: Prepped) -> None:
    _, meta = prepped_page
    assert meta["bands"], "prep produced no bands"
    assert (tmp_path / "work" / "synth" / "page.jpg").is_file()
    assert (tmp_path / "work" / "synth" / "bands_view").is_dir()


@needs_pil
@prep_group
def test_run_prep_emits_line_geometry(tmp_path: Path, prepped_page: Prepped) -> None:
    _, meta = prepped_page
    lines = meta.get("lines")
    assert lines, "prep should detect per-line geometry in meta.json"
    assert all(ln["y0"] < ln["y1"] and ln["x0"] < ln["x1"] for ln in lines)
    assert all(0 <= ln["band"] < len(meta["bands"]) for ln in lines)


def _runtime(tmp_path: Path, replies: list[str], *,
             prepare: Prepare | None = None) -> tuple[JobStore, ScriptedBackend, AgentRuntime]:
    store = JobStore(tmp_path / "jobs.db")
    backend = ScriptedBackend(replies)
    runtime = AgentRuntime(
        store, Router(store), backend=backend,
        transition=lambda jid, st, **kw: store.update_status(jid, st, **kw),
        notify_progress=lambda jid, pct: store.set_progress(jid, pct),
        sandbox_factory=PlainSandbox, agents_root=tmp_path / "agents",
        prepare=prepare)
    return store, backend, runtime


def test_read_image_attaches_wire_data_uri(tmp_path: Path) -> None:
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
    if has_pil():
        from PIL import Image
        ws = tmp_path / "agents" / job.id / "workspace"
        ws.mkdir(parents=True)
        Image.new("RGB", (8, 8), (200, 180, 140)).save(ws / "band.jpg")
    done = runtime.run(job.id)
    assert done.status is JobStatus.SUCCEEDED
    ctx = store.get_ml_context(job.id)
    image_msgs = [m for m in ctx.messages if m.images]
    if has_pil():
        assert image_msgs and image_msgs[0].images[0]["path"] == "band.jpg"
        # the next backend call (after read_image appended the image)
        # sees the wire form
        wire = [m for m in backend.calls[2] if m.images][0]
        assert wire.images[0]["url"].startswith("data:image/jpeg;base64,")


def test_validate_tool_reports_structural_errors(tmp_path: Path) -> None:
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


def test_validate_promotions_flag(tmp_path: Path) -> None:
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


@needs_pil
@prep_group
def test_crop_line_and_band_specs(tmp_path: Path, prepped_page: Prepped) -> None:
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


@needs_pil
@prep_group
def test_crop_and_make_view_tools(tmp_path: Path, prepped_page: Prepped) -> None:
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


def test_read_trace_reads_database_only(tmp_path: Path) -> None:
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

"""The prepare hook: which files a stage job finds in its workspace."""

from pathlib import Path

from orchestrator import JobStore
from orchestrator.cookbook.staging import prepare_hook, stage_state, toolkit_dir
from orchestrator.ml import MLContext, MLJobSpec


def test_prepare_hook_stages_and_returns_context(tmp_path: Path) -> None:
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


def test_prepare_hook_ignores_non_cookbook_jobs(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    job = store.create_job(MLJobSpec(prompt="go", model="glimmer-1.5"),
                           owner_id="operator")
    assert prepare_hook(job, tmp_path / "ws") is None

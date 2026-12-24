"""The store: jobs, their tree, artifacts, conversations and serving pods."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from orchestrator import (
    SCHEMA_VERSION,
    ArtifactKind, ChatMessage, CPUJobSpec, InvalidTransitionError, Job, JobKind,
    JobNotFoundError, JobStatus, LifetimeMode, MLContext, MLJobSpec, JobStore,
    PodSpec, PodStatus, default_db_path,
)


@pytest.fixture
def store(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "jobs.db")


def cpu_spec(**kw: Any) -> CPUJobSpec:
    return CPUJobSpec(shape="cpu3c-8", image="python:3.12-slim", command="python job.py", **kw)


def ml_spec(**kw: Any) -> MLJobSpec:
    return MLJobSpec(prompt=kw.pop("prompt", "Do the thing."),
                     model=kw.pop("model", "glimmer-1.5-1.8Mctx"),
                     allowed_tools=("cpu_job",), **kw)


def test_create_and_get_cpu_job(store: JobStore) -> None:
    job = store.create_job(cpu_spec(), owner_id="user:zbign", name="train")
    assert job.kind is JobKind.CPU and job.status is JobStatus.QUEUED and job.progress_pct == 0.0
    assert store.get_job(job.id) == job
    with pytest.raises(JobNotFoundError):
        store.get_job("nope")
    with pytest.raises(JobNotFoundError):
        store.create_job(cpu_spec(), owner_id="user:zbign", parent_job_id="ghost")


def test_status_transitions_and_timestamps(store: JobStore) -> None:
    job = store.create_job(cpu_spec(), owner_id="user:zbign")
    with pytest.raises(InvalidTransitionError):
        store.update_status(job.id, JobStatus.RUNNING)  # queued -> running skips provisioning
    job = store.update_status(job.id, JobStatus.PROVISIONING)
    job = store.attach_instance(job.id, "inst-1", provider="runpod", shape="cpu3c-8")
    assert job.instance_id == "inst-1" and job.started_at is not None and job.finished_at is None
    job = store.update_status(job.id, JobStatus.SETUP)
    job = store.set_progress(job.id, 40.0)
    assert job.progress_pct == 40.0
    job = store.update_status(job.id, JobStatus.RUNNING, progress_pct=60.0)
    job = store.update_status(job.id, JobStatus.SUCCEEDED, progress_pct=100.0, exit_code=0)
    assert job.is_terminal and job.finished_at is not None and job.exit_code == 0
    with pytest.raises(InvalidTransitionError):
        store.update_status(job.id, JobStatus.RUNNING)
    with pytest.raises(InvalidTransitionError):
        store.set_progress(job.id, 10.0)  # terminal: progress locked
    with pytest.raises(ValueError):
        store.set_progress(store.create_job(cpu_spec(), owner_id="u").id, 101.0)


def test_ml_job_can_skip_setup_and_succeed_from_running(store: JobStore) -> None:
    job = store.create_job(ml_spec(), owner_id="user:zbign")
    store.update_status(job.id, JobStatus.PROVISIONING)
    store.update_status(job.id, JobStatus.RUNNING)
    assert store.update_status(job.id, JobStatus.SUCCEEDED).status is JobStatus.SUCCEEDED


def test_reopen_terminal_ml_job(store: JobStore) -> None:
    job = store.create_job(ml_spec(), owner_id="user:zbign")
    with pytest.raises(ValueError, match="not terminal"):
        store.reopen(job.id)
    store.update_status(job.id, JobStatus.PROVISIONING)
    store.update_status(job.id, JobStatus.RUNNING)
    store.update_status(job.id, JobStatus.FAILED, error="max_turns (80) exceeded")
    reopened = store.reopen(job.id)
    assert reopened.status is JobStatus.RUNNING
    assert reopened.error is None and reopened.finished_at is None
    cpu = store.create_job(cpu_spec(), owner_id="user:zbign")
    store.update_status(cpu.id, JobStatus.ALLOCATING)
    store.update_status(cpu.id, JobStatus.FAILED, error="boom")
    with pytest.raises(ValueError, match="only ML jobs"):
        store.reopen(cpu.id)


def max_turns(job: Job) -> int | None:
    assert isinstance(job.spec, MLJobSpec)
    return job.spec.max_turns


def test_set_max_turns_on_ml_job(store: JobStore) -> None:
    job = store.create_job(ml_spec(max_turns=80), owner_id="user:zbign")
    assert max_turns(store.set_max_turns(job.id, 200)) == 200
    assert max_turns(store.get_job(job.id)) == 200
    assert max_turns(store.set_max_turns(job.id, None)) is None
    cpu = store.create_job(cpu_spec(), owner_id="user:zbign")
    with pytest.raises(ValueError, match="only ML jobs"):
        store.set_max_turns(cpu.id, 10)


def test_ownership_children_and_lineage(store: JobStore) -> None:
    ml = store.create_job(ml_spec(), owner_id="user:zbign", name="agent")
    cpu = store.create_job(cpu_spec(), owner_id="user:zbign", parent_job_id=ml.id, name="worker")
    assert store.children(ml.id) == [cpu]
    assert [j.id for j in store.lineage(cpu.id)] == [ml.id, cpu.id]
    assert store.list_jobs(owner_id="user:zbign", parent_job_id=ml.id) == [cpu]
    assert store.list_jobs(kind=JobKind.ML) == [ml]


def test_artifacts(store: JobStore) -> None:
    job = store.create_job(cpu_spec(), owner_id="user:zbign")
    art = store.record_artifact(job.id, kind=ArtifactKind.LOG, name="setup.log",
                                remote_path="/workspace/job/setup.log", size_bytes=42)
    assert store.get_artifact(art.id) == art
    assert store.list_artifacts(job.id, kind=ArtifactKind.LOG) == [art]
    assert store.list_artifacts(job.id, kind=ArtifactKind.OUTPUT) == []
    with pytest.raises(ValueError):
        store.record_artifact(job.id, kind=ArtifactKind.OUTPUT, name="x")  # no path at all


def test_ml_context_seeded_updated_and_appended(store: JobStore) -> None:
    job = store.create_job(ml_spec(context=MLContext(
        messages=[ChatMessage(role="user", content="Do the thing.")])), owner_id="user:zbign")
    ctx = store.get_ml_context(job.id)
    assert ctx.version == 1 and ctx.messages[0].content == "Do the thing."
    ctx = store.append_message(job.id, ChatMessage(role="assistant", content="On it."))
    assert ctx.version == 2 and len(ctx.messages) == 2
    ctx = store.set_ml_context(job.id, MLContext(job_id=job.id, messages=ctx.messages,
                                                 summary="Working.", state={"turn": 2}))
    assert ctx.version == 3 and ctx.summary == "Working." and ctx.state["turn"] == 2
    # resume: a fresh store over the same file sees the latest context, not the spec's
    again = JobStore(store.path)
    assert again.get_ml_context(job.id).summary == "Working."
    cpu = store.create_job(cpu_spec(), owner_id="user:zbign")
    with pytest.raises(ValueError):
        store.get_ml_context(cpu.id)


def test_pods_are_named_by_load_and_jobs_attach_via_pod(store: JobStore) -> None:
    assert store.find_pod_for("glimmer-1.5-1.8Mctx") is None
    pod = store.create_pod(PodSpec(model="glimmer-1.5-1.8Mctx", shape="gpu:NVIDIA A100 80GB PCIe",
                                   max_jobs=2), owner_id="user:zbign")
    assert pod.pod_key == "glimmer-1.5-1.8Mctx:1"  # orchestrator names it, not the spec
    assert store.find_pod_for("glimmer-1.5-1.8Mctx") == pod
    a = store.create_job(ml_spec(), owner_id="user:zbign")
    b = store.create_job(ml_spec(prompt="Other."), owner_id="user:zbign")
    store.assign_pod(a.id, pod.pod_key)
    store.assign_pod(b.id, pod.pod_key)
    assert store.find_pod_for("glimmer-1.5-1.8Mctx") is None  # at max_jobs=2
    assert {j.id for j in store.jobs_by_pod(pod.pod_key)} == {a.id, b.id}
    # a third job gets the next pod
    assert store.create_pod(PodSpec(model="glimmer-1.5-1.8Mctx", shape="gpu:NVIDIA A100 80GB PCIe"),
                            owner_id="user:zbign").pod_key == "glimmer-1.5-1.8Mctx:2"
    # attach via the pod: both jobs see the instance
    store.attach_pod_instance(pod.pod_key, "inst-1", provider="runpod")
    assert {j.id for j in store.list_jobs(instance_id="inst-1")} == {a.id, b.id}
    store.update_pod_status(pod.pod_key, PodStatus.RUNNING)
    with pytest.raises(InvalidTransitionError):
        store.update_pod_status(pod.pod_key, PodStatus.PROVISIONING)


def test_pod_assignment_guards(store: JobStore) -> None:
    pod = store.create_pod(PodSpec(model="glimmer-1.5-1.8Mctx", shape="gpu:X"), owner_id="u")
    wrong_model = store.create_job(ml_spec(prompt="p", model="other-model"), owner_id="u")
    with pytest.raises(ValueError):
        store.assign_pod(wrong_model.id, pod.pod_key)
    cpu = store.create_job(cpu_spec(), owner_id="u")
    with pytest.raises(ValueError):
        store.assign_pod(cpu.id, pod.pod_key)
    with pytest.raises(ValueError):  # ML jobs never attach an instance directly
        store.attach_instance(store.create_job(ml_spec(), owner_id="u").id, "i", provider="p")


def test_cpu_lifetime_persists(store: JobStore) -> None:
    job = store.create_job(
        cpu_spec(lifetime=LifetimeMode.TERMINATE_TIME_BOUND, lifetime_bound_s=1800),
        owner_id="user:zbign")
    spec = store.get_job(job.id).spec
    assert isinstance(spec, CPUJobSpec) and spec.lifetime is LifetimeMode.TERMINATE_TIME_BOUND


def test_persistence_and_schema_version(tmp_path: Path) -> None:
    path = tmp_path / "jobs.db"
    JobStore(path).create_job(cpu_spec(), owner_id="user:zbign")
    reopened = JobStore(path)
    assert reopened.schema_version() == SCHEMA_VERSION
    assert len(reopened.list_jobs()) == 1
    assert json.loads(reopened.get_job(reopened.list_jobs()[0].id).spec.to_json())["shape"] == "cpu3c-8"
    with sqlite3.connect(path) as conn:  # the file really is sqlite, and WAL left sidecars only
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall() \
            == [("artifacts",), ("cpu_runs",), ("jobs",), ("meta",), ("ml_contexts",),
                ("notifications",), ("pods",)]


def test_default_db_path_honours_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ORCHESTRATOR_DB", str(tmp_path / "custom.db"))
    assert default_db_path() == tmp_path / "custom.db"
    monkeypatch.delenv("ORCHESTRATOR_DB")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert default_db_path() == tmp_path / "xdg" / "orchestrator" / "jobs.db"

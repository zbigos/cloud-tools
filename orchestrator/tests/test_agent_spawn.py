"""Jobs an agent starts: their specs, their depth, and what comes back."""

from __future__ import annotations

import json
from pathlib import Path

from agent_helpers import make_runtime, ml_job, scripted_runtime
from orchestrator.agent.backends import ScriptedBackend
from orchestrator.cpu import CPUJobSpec
from orchestrator.ml import MLJobSpec
from orchestrator.schema import JobKind, JobStatus
from orchestrator.store import JobStore


def test_agent_spawns_cpu_job_as_child(tmp_path: Path) -> None:
    spec = {"shape": "cpu3c-2", "image": "python:3.12-slim",
            "command": "python3 raytracer.py --width 320 --height 180",
            "upload": ".", "downloads": [{"remote": "out.ppm", "local": "out.ppm"}]}
    replies = [
        json.dumps({"tool": "spawn_cpu_job", "args": {"spec": spec}}),
        # job_status needs the id the spawn returned; script a follow-up via a
        # second backend run is overkill -- instead finish and inspect below.
        json.dumps({"final": "spawned"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store)
    done = runtime.run(job.id)

    assert done.status is JobStatus.SUCCEEDED
    children = [j for j in store.list_jobs() if j.parent_job_id == job.id]
    assert len(children) == 1
    assert children[0].kind.value == "cpu"
    assert isinstance(children[0].spec, CPUJobSpec)
    assert children[0].spec.command == spec["command"]
    # the tool result carried the child id back to the model
    tool_msgs = [m for m in store.get_ml_context(job.id).messages if m.role == "tool"]
    assert children[0].id in tool_msgs[0].content


def test_spawn_cpu_job_stages_paths_beside_the_workspace(tmp_path: Path) -> None:
    spec = {"shape": "cpu3c-2", "image": "python:3.12-slim",
            "command": "python3 raytracer.py", "upload": ".",
            "downloads": [{"remote": "band0.ppm", "local": "band0.ppm"}]}
    store, backend, runtime = scripted_runtime(
        tmp_path, [json.dumps({"tool": "spawn_cpu_job", "args": {"spec": spec}}),
                   json.dumps({"final": "done"})])
    job = ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    child = [j for j in store.list_jobs() if j.parent_job_id == job.id][0]
    agent_dir = tmp_path / "agents" / job.id  # see cpu_jobs/files.py
    assert isinstance(child.spec, CPUJobSpec)
    assert child.spec.upload == str(agent_dir / "outgoing" / child.id)
    assert child.spec.downloads[0].local == str(agent_dir / "incoming" / child.id / "0" / "band0.ppm")


def test_agent_invalid_cpu_spec_gets_error_and_recovers(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "spawn_cpu_job", "args": {"spec": {"shape": "cpu3c-2"}}}),
        json.dumps({"final": "fixed the spec, done"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    assert store.list_jobs(kind=JobKind.CPU) == []


def test_spawn_ml_job_creates_child_with_parent_linkage(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"name": "panel-1",
                             "spec": {"prompt": "draw panel 1", "model": "glimmer-1.5",
                                      "max_turns": 5}}}),
        json.dumps({"final": "delegated"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store)
    done = runtime.run(job.id)

    assert done.status is JobStatus.SUCCEEDED
    children = store.children(job.id)
    assert len(children) == 1
    child = children[0]
    assert child.kind is JobKind.ML
    assert child.parent_job_id == job.id
    assert child.name == "panel-1"
    assert isinstance(child.spec, MLJobSpec)
    assert child.spec.prompt == "draw panel 1"
    assert child.spec.max_turns == 5


def test_spawn_ml_job_prompt_file(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "child_prompt.txt",
                             "content": "draw panel 2\ncontinuing the story\n"}}),
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"name": "panel-2",
                             "spec": {"model": "glimmer-1.5", "max_turns": 40},
                             "prompt_file": "child_prompt.txt"}}),
        json.dumps({"final": "delegated"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED

    children = store.children(job.id)
    assert len(children) == 1
    assert isinstance(children[0].spec, MLJobSpec)
    assert children[0].spec.prompt == "draw panel 2\ncontinuing the story\n"
    assert children[0].spec.max_turns == 40


def test_spawn_ml_job_prompt_file_missing_and_conflict(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"model": "glimmer-1.5"},
                             "prompt_file": "nope.txt"}}),
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"prompt": "inline", "model": "glimmer-1.5"},
                             "prompt_file": "child_prompt.txt"}}),
        json.dumps({"final": "handled"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store)
    runtime.run(job.id)

    assert store.children(job.id) == []
    tool_msgs = [m.content for m in store.get_ml_context(job.id).messages
                 if m.role == "tool" and m.name == "spawn_ml_job"]
    assert "cannot read prompt_file" in tool_msgs[0]
    assert "not both" in tool_msgs[1]


def test_spawn_ml_job_rejects_invalid_spec(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"prompt": "no model here"}}}),
        json.dumps({"final": "handled"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store)
    runtime.run(job.id)

    assert store.children(job.id) == []
    tool_msgs = [m.content for m in store.get_ml_context(job.id).messages
                 if m.role == "tool" and m.name == "spawn_ml_job"]
    assert "invalid MLJobSpec" in tool_msgs[0]


def test_spawn_ml_job_depth_cap(tmp_path: Path) -> None:
    # root (0) -> child (1) -> grandchild (2): the grandchild may not spawn.
    store = JobStore(tmp_path / "jobs.db")
    root = store.create_job(MLJobSpec(prompt="root", model="glimmer-1.5"),
                            owner_id="operator")
    child = store.create_job(MLJobSpec(prompt="child", model="glimmer-1.5"),
                             owner_id="operator", parent_job_id=root.id)
    grandchild = store.create_job(MLJobSpec(prompt="grandchild", model="glimmer-1.5"),
                                  owner_id="operator", parent_job_id=child.id)
    backend = ScriptedBackend([
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"prompt": "too deep", "model": "glimmer-1.5"}}}),
        json.dumps({"final": "stopped"}),
    ])
    runtime = make_runtime(store, backend, tmp_path)
    runtime.run(grandchild.id)

    assert store.children(grandchild.id) == []
    tool_msgs = [m.content for m in store.get_ml_context(grandchild.id).messages
                 if m.role == "tool" and m.name == "spawn_ml_job"]
    assert "depth cap" in tool_msgs[0]


def test_spawn_ml_job_gated_by_allowed_tools(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "spawn_ml_job",
                    "args": {"spec": {"prompt": "x", "model": "glimmer-1.5"}}}),
        json.dumps({"final": "ok"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store, allowed_tools=("exec", "write_file"))
    runtime.run(job.id)

    assert store.children(job.id) == []
    tool_msgs = [m.content for m in store.get_ml_context(job.id).messages
                 if m.role == "tool" and m.name == "spawn_ml_job"]
    assert "not allowed" in tool_msgs[0]


def test_child_outputs_collected_into_parent_workspace(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    parent = store.create_job(MLJobSpec(prompt="edit", model="glimmer-1.5"),
                              owner_id="operator")
    child = store.create_job(MLJobSpec(prompt="draw panel 1", model="glimmer-1.5"),
                             owner_id="operator", parent_job_id=parent.id)
    backend = ScriptedBackend([
        json.dumps({"tool": "write_file",
                    "args": {"path": "panel.svg",
                             "content": "<svg viewBox=\"0 0 800 600\"></svg>\n"}}),
        json.dumps({"final": "panel drawn"}),
    ])
    runtime = make_runtime(store, backend, tmp_path)
    runtime.run(child.id)

    collected = tmp_path / "agents" / parent.id / "workspace" / "children" / child.id / "panel.svg"
    assert collected.read_text() == '<svg viewBox="0 0 800 600"></svg>\n'

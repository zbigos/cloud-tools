"""Job and pod definitions: defaults, what they refuse, and the way through JSON."""

import json
from datetime import datetime, timezone

import pytest

from orchestrator import (
    ALLOWED_TRANSITIONS, CPUJobSpec, ChatMessage, DownloadSpec, Job, JobKind,
    JobSpec, JobStatus, LifetimeMode, MLContext, MLJobSpec, PodSpec, spec_from_dict,
)
from orchestrator.schema import _jsonable


def test_cpu_spec_defaults_and_json_round_trip() -> None:
    spec = CPUJobSpec(shape="cpu3c-8", image="python:3.12-slim", command="python train.py",
                      setup_commands=("python -c 'import sys'",), downloads=(DownloadSpec("results", "/tmp/out"),))
    back = CPUJobSpec.from_json(spec.to_json())
    assert back == spec
    assert back.setup_commands == ("python -c 'import sys'",) and back.disk_gb == 10
    assert back.downloads[0].remote == "results"


def test_cpu_spec_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        CPUJobSpec(shape="", image="x", command="true")
    with pytest.raises(ValueError):
        CPUJobSpec(shape="cpu3c-2", image="x", command="true", disk_gb=0)
    with pytest.raises(ValueError):
        CPUJobSpec.from_dict({"shape": "cpu3c-2", "image": "x", "command": "true", "bogus": 1})
    # legacy field is gone: lifetime control is lifetime + lifetime_bound_s
    with pytest.raises(ValueError):
        CPUJobSpec.from_dict({"shape": "cpu3c-2", "image": "x", "command": "true",
                              "max_runtime_s": 60})


def test_specs_are_job_spec_abc_subclasses() -> None:
    cpu = CPUJobSpec(shape="s", image="i", command="c")
    ml = MLJobSpec(prompt="p", model="m")
    assert isinstance(cpu, JobSpec) and isinstance(ml, JobSpec)
    assert cpu.kind is JobKind.CPU and ml.kind is JobKind.ML
    assert cpu.lifetime is LifetimeMode.TERMINATE_WHEN_DONE and cpu.lifetime_bound_s is None


def test_lifetime_time_bound_requires_bound() -> None:
    bound = CPUJobSpec(shape="s", image="i", command="c",
                       lifetime=LifetimeMode.TERMINATE_TIME_BOUND, lifetime_bound_s=1800)
    assert bound.to_dict()["lifetime"] == "terminate_time_bound"
    assert CPUJobSpec.from_json(bound.to_json()) == bound
    with pytest.raises(ValueError):
        CPUJobSpec(shape="s", image="i", command="c", lifetime=LifetimeMode.TERMINATE_TIME_BOUND)
    with pytest.raises(ValueError):
        CPUJobSpec(shape="s", image="i", command="c",
                   lifetime=LifetimeMode.TERMINATE_TIME_BOUND, lifetime_bound_s=-5)
    with pytest.raises(ValueError):  # a bound only makes sense for TIME_BOUND
        CPUJobSpec(shape="s", image="i", command="c", lifetime_bound_s=60)
    with pytest.raises(ValueError):
        CPUJobSpec(shape="s", image="i", command="c",
                   lifetime=LifetimeMode.NO_TERMINATE, lifetime_bound_s=60)
    with pytest.raises(ValueError):
        CPUJobSpec.from_dict({"shape": "s", "image": "i", "command": "c", "lifetime": "forever"})


def test_ml_spec_is_agent_only_no_lifetime_or_cost() -> None:
    # Lifetime and pod assignment belong to the Pod, not the agent spec.
    spec = MLJobSpec(prompt="p", model="m")
    assert MLJobSpec.from_json(spec.to_json()) == spec
    for bad in ({"lifetime": "no_terminate"}, {"lifetime_bound_s": 60},
                {"pod_key": "x:1"}, {"max_cost_per_hr": 1.0}):
        with pytest.raises(ValueError):
            MLJobSpec.from_dict({"prompt": "p", "model": "m", **bad})


def test_pod_spec_lifetime() -> None:
    pod = PodSpec(model="glimmer-1.5-1.8Mctx", shape="gpu:NVIDIA A100 80GB PCIe")
    assert pod.lifetime is LifetimeMode.TERMINATE_WHEN_DONE and pod.max_jobs == 4
    assert PodSpec.from_json(pod.to_json()) == pod
    with pytest.raises(ValueError):  # TIME_BOUND needs a bound, as on CPU specs
        PodSpec(model="m", shape="s", lifetime=LifetimeMode.TERMINATE_TIME_BOUND)


def test_ml_spec_round_trip_and_context() -> None:
    spec = MLJobSpec(
        prompt="Fix the failing tests.", model="glimmer-1.5-1.8Mctx",
        system_prompt="You are an agent.", allowed_tools=("cpu_job",), inputs=("art-1",),
        context=MLContext(messages=[ChatMessage(role="user", content="Fix the failing tests.")],
                          summary="Started.", state={"turn": 1}),
    )
    back = MLJobSpec.from_json(spec.to_json())
    assert back == spec
    assert back.context.messages[0].role == "user" and back.context.state["turn"] == 1
    with pytest.raises(ValueError):
        MLJobSpec(prompt="", model="m")
    with pytest.raises(ValueError):
        ChatMessage(role="narrator", content="x")


def test_spec_from_dict_dispatches_on_kind() -> None:
    assert isinstance(spec_from_dict(JobKind.CPU, {"shape": "s", "image": "i", "command": "c"}), CPUJobSpec)
    assert isinstance(spec_from_dict(JobKind.ML, {"prompt": "p", "model": "m"}), MLJobSpec)


def test_job_rejects_mismatched_spec_and_bad_progress() -> None:
    spec = CPUJobSpec(shape="s", image="i", command="c")
    now = datetime.now(timezone.utc)
    with pytest.raises(ValueError):
        Job(id="j", kind=JobKind.ML, status=JobStatus.QUEUED, owner_id="u", spec=spec,
            created_at=now, updated_at=now)
    with pytest.raises(ValueError):
        Job(id="j", kind=JobKind.CPU, status=JobStatus.QUEUED, owner_id="u", spec=spec,
            created_at=now, updated_at=now, progress_pct=101)


def test_status_lifecycle_is_a_dag_ending_in_terminals() -> None:
    # every non-terminal has an outgoing edge; terminal states have none
    for status, targets in ALLOWED_TRANSITIONS.items():
        if status.value in ("succeeded", "failed", "cancelled"):
            assert targets == frozenset()
        else:
            assert targets, status
    assert JobStatus.RUNNING in ALLOWED_TRANSITIONS[JobStatus.SETUP]
    assert JobStatus.RUNNING not in ALLOWED_TRANSITIONS[JobStatus.QUEUED]  # must provision first


def test_job_to_json_is_plain_jsonable() -> None:
    spec = CPUJobSpec(shape="s", image="i", command="c")
    now = datetime.now(timezone.utc)
    job = Job(id="j", kind=JobKind.CPU, status=JobStatus.QUEUED, owner_id="u", spec=spec,
              created_at=now, updated_at=now)
    assert json.loads(job.to_json())["kind"] == "cpu"
    assert _jsonable(JobStatus.RUNNING) == "running"


def test_chat_message_images_round_trip() -> None:
    msg = ChatMessage("user", "[image: band_00.jpg]",
                      images=({"path": "band_00.jpg", "media_type": "image/jpeg"},))
    assert ChatMessage.from_dict(msg.to_dict()) == msg
    assert ChatMessage.from_dict({"role": "user", "content": "hi"}).images == ()
    with pytest.raises(ValueError):
        ChatMessage("user", "hi", images=({"media_type": "image/jpeg"},))

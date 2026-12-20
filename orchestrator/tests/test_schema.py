import pytest

from orchestrator import (
    ALLOWED_TRANSITIONS, CPUJobSpec, ChatMessage, DownloadSpec, Job, JobKind,
    JobStatus, MLContext, MLJobSpec, spec_from_dict,
)
from orchestrator.schema import _jsonable


def test_cpu_spec_defaults_and_json_round_trip():
    spec = CPUJobSpec(shape="cpu3c-8", image="python:3.12-slim", command="python train.py",
                      setup_commands=("python -c 'import sys'",), downloads=(DownloadSpec("results", "/tmp/out"),))
    back = CPUJobSpec.from_json(spec.to_json())
    assert back == spec
    assert back.setup_commands == ("python -c 'import sys'",) and back.disk_gb == 10
    assert back.downloads[0].remote == "results"


def test_cpu_spec_rejects_bad_values():
    with pytest.raises(ValueError):
        CPUJobSpec(shape="", image="x", command="true")
    with pytest.raises(ValueError):
        CPUJobSpec(shape="cpu3c-2", image="x", command="true", disk_gb=0)
    with pytest.raises(ValueError):
        CPUJobSpec(shape="cpu3c-2", image="x", command="true", max_runtime_s=-1)
    with pytest.raises(ValueError):
        CPUJobSpec.from_dict({"shape": "cpu3c-2", "image": "x", "command": "true", "bogus": 1})


def test_ml_spec_round_trip_and_context():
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


def test_spec_from_dict_dispatches_on_kind():
    assert isinstance(spec_from_dict(JobKind.CPU, {"shape": "s", "image": "i", "command": "c"}), CPUJobSpec)
    assert isinstance(spec_from_dict(JobKind.ML, {"prompt": "p", "model": "m"}), MLJobSpec)


def test_job_rejects_mismatched_spec_and_bad_progress():
    spec = CPUJobSpec(shape="s", image="i", command="c")
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    with pytest.raises(ValueError):
        Job(id="j", kind=JobKind.ML, status=JobStatus.QUEUED, owner_id="u", spec=spec,
            created_at=now, updated_at=now)
    with pytest.raises(ValueError):
        Job(id="j", kind=JobKind.CPU, status=JobStatus.QUEUED, owner_id="u", spec=spec,
            created_at=now, updated_at=now, progress_pct=101)


def test_status_lifecycle_is_a_dag_ending_in_terminals():
    # every non-terminal has an outgoing edge; terminal states have none
    for status, targets in ALLOWED_TRANSITIONS.items():
        if status.value in ("succeeded", "failed", "cancelled"):
            assert targets == frozenset()
        else:
            assert targets, status
    assert JobStatus.RUNNING in ALLOWED_TRANSITIONS[JobStatus.SETUP]
    assert JobStatus.RUNNING not in ALLOWED_TRANSITIONS[JobStatus.QUEUED]  # must provision first


def test_job_to_json_is_plain_jsonable():
    import json
    spec = CPUJobSpec(shape="s", image="i", command="c")
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    job = Job(id="j", kind=JobKind.CPU, status=JobStatus.QUEUED, owner_id="u", spec=spec,
              created_at=now, updated_at=now)
    assert json.loads(job.to_json())["kind"] == "cpu"
    assert _jsonable(JobStatus.RUNNING) == "running"

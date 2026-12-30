"""CPU jobs wait while the account's vCPU and GPU limits are used up."""

from pathlib import Path

import pytest
from cpu_app import CpuApp

from orchestrator import Job, JobStatus
from orchestrator.cpu_jobs.quota import needs


@pytest.fixture
def c(tmp_path: Path) -> CpuApp:
    app = CpuApp(tmp_path)
    app.store.set_setting("launch_batch", "16")
    app.podctl.hold("running")
    return app


def _started(c: CpuApp, *jobs: Job) -> list[bool]:
    """After a tick: which of these left the queue?"""
    c.app.tick()
    return [c.status(j) is not JobStatus.QUEUED for j in jobs]


def _note(c: CpuApp, job: Job) -> str:
    return c.app.ledger.waiting_notes().get(job.id, "")


@pytest.mark.parametrize(("shape", "need"), [
    ("cpu3c-8", ("vCPUs", 8)), ("cpu5c-32", ("vCPUs", 32)), ("gpu:NVIDIA A40", ("GPUs", 1)),
    ("gpu:NVIDIA RTX PRO 6000:4", ("GPUs", 4)), ("cpu-2-4", None), ("None", None),
])
def test_what_a_shape_needs(shape: str, need: tuple[str, int] | None) -> None:
    assert needs(shape) == need


def test_jobs_wait_for_vcpus_and_go_on_when_some_are_free(c: CpuApp) -> None:
    jobs = [c.job(shape="cpu3c-32") for _ in range(3)]
    assert _started(c, *jobs) == [True, True, False]
    assert _started(c, *jobs) == [True, True, False]  # also once the pods are listed
    assert _note(c, jobs[2]) == "waiting for vCPUs: needs 32, but 64 of 64 are in use"
    c.podctl.release("running")
    c.tick_until(c.settled)
    assert all(c.status(j) is JobStatus.SUCCEEDED for j in jobs) and len(c.podctl.created) == 3


def test_gpus_and_vcpus_are_counted_separately(c: CpuApp) -> None:
    c.podctl.add_pod("somebody-elses", "gpu:NVIDIA A40:6")
    c.podctl.add_pod("switched-off", "gpu:NVIDIA A40:8", status="stopped")
    gpu = [c.job(shape="gpu:NVIDIA A40:2"), c.job(shape="gpu:NVIDIA A40")]
    cpu = c.job(shape="cpu3c-32")
    assert _started(c, *gpu, cpu) == [True, False, True]
    assert _note(c, gpu[1]) == "waiting for GPUs: needs 1, but 8 of 8 are in use"


def test_a_big_job_is_not_overtaken_by_small_ones(c: CpuApp) -> None:
    c.podctl.add_pod("other", "cpu3c-32")
    first, big, small = c.job(shape="cpu3c-16"), c.job(shape="cpu3c-32"), c.job(shape="cpu3c-2")
    assert _started(c, first, big, small) == [True, False, False]
    assert _note(c, small) == ("waiting for vCPUs: needs 2, but 48 of 64 are in use, "
                               "and older jobs wait for 32")


def test_a_job_that_can_never_fit_fails_and_holds_up_nobody(c: CpuApp) -> None:
    huge, normal = c.job(shape="cpu3c-128"), c.job()
    assert _started(c, huge, normal) == [True, True]
    assert c.status(huge) is JobStatus.FAILED
    assert c.error(huge) == "cpu3c-128 needs 128 vCPUs, and the account's limit is 64 (max_vcpus)"


def test_a_higher_limit_applies_at_once(c: CpuApp) -> None:
    jobs = [c.job(shape="cpu3c-64"), c.job(shape="cpu3c-64")]
    assert _started(c, *jobs) == [True, False]
    c.store.set_setting("max_vcpus", "256")
    assert _started(c, *jobs) == [True, True]


def test_the_last_known_pods_count_while_podctl_ls_fails(c: CpuApp) -> None:
    c.podctl.add_pod("other", "cpu3c-32")
    first, second = c.job(shape="cpu3c-32"), c.job(shape="cpu3c-32")
    assert _started(c, first, second) == [True, False]
    c.podctl.behave(ls_fails=1)
    assert _started(c, second) == [False]


def test_a_refusal_at_the_limit_is_never_a_failed_attempt(c: CpuApp) -> None:
    c.podctl.release("running")
    c.podctl.behave(over_limit=8)  # more often than a job may fail
    job = c.job()

    def tick() -> bool:
        c.store.set_setting("launch_backoff", "")  # don't wait out the pause
        run = c.app.ledger.get(job.id)
        if run and run.not_before:
            assert run.failures == 0 and "CPU_CONCURRENCY_EXCEEDED" in (run.note or "")
            c.app.ledger.update(job.id, not_before=None)
        return c.status(job) is JobStatus.SUCCEEDED

    c.tick_until(tick)
    assert len(c.podctl.calls("run")) == 9

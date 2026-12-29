"""The ``podctl run`` command line built from a job's spec."""

from pathlib import Path
from typing import Any

from orchestrator.cpu import CPUJobSpec, DownloadSpec
from orchestrator.cpu_jobs.executor import build_run_argv
from orchestrator.schema import LifetimeMode


def _spec(**kw: Any) -> CPUJobSpec:
    return CPUJobSpec(shape="cpu3c-2", image="python:3.12-slim", command="python3 job.py", **kw)


def _values(argv: list[str], flag: str, count: int = 1) -> list[list[str]]:
    return [argv[i + 1:i + 1 + count] for i, arg in enumerate(argv) if arg == flag]


def test_basic_command_line() -> None:
    argv = build_run_argv(_spec(upload="."), base_dir=Path("/work"), pod_name="orch-1", events=Path("/r/events.jsonl"))
    assert argv[:2] == ["podctl", "run"] and argv[-3:] == ["-y", "--", "python3 job.py"]
    assert _values(argv, "--upload") == [["/work"]]
    assert _values(argv, "--name") == [["orch-1"]] and _values(argv, "--events") == [["/r/events.jsonl"]]
    assert _values(argv, "--max-runtime") == [["1800s"]] and "--keep" not in argv


def test_environment_and_every_download_are_passed() -> None:
    argv = build_run_argv(_spec(env={"TOKEN": "x", "N": "2"},
                                downloads=(DownloadSpec("a", "A"), DownloadSpec("b", "/abs/B"))), base_dir=Path("/w"))
    assert _values(argv, "--env") == [["TOKEN=x"], ["N=2"]]
    assert _values(argv, "--download", 2) == [["a", "/w/A"], ["b", "/abs/B"]]


def test_setup_commands_and_given_runtime() -> None:
    argv = build_run_argv(_spec(setup_commands=("pip install -e .",)), max_runtime_s=95)
    assert argv[-1] == "pip install -e . && python3 job.py"
    assert _values(argv, "--max-runtime") == [["95s"]]


def test_no_terminate_keeps_the_pod_without_a_deadline() -> None:
    argv = build_run_argv(_spec(lifetime=LifetimeMode.NO_TERMINATE))
    assert "--keep" in argv and _values(argv, "--max-runtime") == [["0"]]

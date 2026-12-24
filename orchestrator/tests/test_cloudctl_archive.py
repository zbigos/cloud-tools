"""``cloudctl archive`` and ``unarchive``."""

import pytest
from job_helpers import backdate, finish, ml_job

from orchestrator import JobStore
from orchestrator.cloudctl.main import main

Cli = tuple[JobStore, pytest.CaptureFixture[str]]


def test_cloudctl_archive_by_name_dry_run_then_yes(db: Cli) -> None:
    store, capsys = db
    keep = ml_job(store, name="synth-transcribe")
    drop = ml_job(store, name="synth-transcribe-trace-review")
    for j in (keep, drop):
        finish(store, j)
    # dry run: lists but changes nothing
    assert main(["--db", str(store.path), "archive", "--name", "*trace-review*"]) == 0
    assert drop.id[:8] in capsys.readouterr().out
    assert store.get_job(drop.id).archived is False
    # --yes archives (nothing is deleted), the parent survives unarchived
    assert main(["--db", str(store.path), "archive", "--name", "*trace-review*",
                 "--yes"]) == 0
    assert "archived 1 job(s)" in capsys.readouterr().out
    assert store.get_job(drop.id).archived is True
    assert store.get_job(keep.id).archived is False
    # unarchive brings it back
    assert main(["--db", str(store.path), "unarchive", "--name", "*trace-review*",
                 "--yes"]) == 0
    assert store.get_job(drop.id).archived is False


def test_cloudctl_archive_older_than_and_nonterminal_guard(db: Cli) -> None:
    store, capsys = db
    old = ml_job(store, name="ancient")
    finish(store, old)
    backdate(store, old.id, 3)
    running = ml_job(store, name="still-running")
    assert main(["--db", str(store.path), "archive", "--older-than", "1h",
                 "--yes"]) == 0
    assert old.id[:8] in capsys.readouterr().out
    assert store.get_job(old.id).archived is True
    assert store.get_job(running.id).archived is False  # non-terminal kept


def test_cloudctl_archive_needs_a_selector(db: Cli) -> None:
    store, capsys = db
    with pytest.raises(SystemExit):
        main(["--db", str(store.path), "archive", "--yes"])

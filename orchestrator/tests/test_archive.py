"""Which jobs leave the dashboard for the archive page: old ones, and those archived by hand."""

import json

import pytest
from job_helpers import backdate, finish, ml_job
from web_client import req

from orchestrator import MLJobSpec
from orchestrator.server import OrchestratorApp


def test_archive_threshold_default_and_set(app: OrchestratorApp) -> None:
    assert app.archive_threshold_h() == 24.0
    app.set_archive_threshold_h(48)
    assert app.archive_threshold_h() == 48.0
    with pytest.raises(ValueError):
        app.set_archive_threshold_h(0)


def test_archive_splits_finished_and_agents(client: tuple[OrchestratorApp, int]) -> None:
    app, port = client
    fresh = finish(app.store, ml_job(app.store, "fresh job"))
    old = finish(app.store, ml_job(app.store, "old job"))
    queued = app.store.create_job(
        MLJobSpec(prompt="still queued", model="glimmer-1.5-1.8Mctx"),
        owner_id="user:zbign")
    assert fresh.name and old.name and queued.name
    backdate(app.store, old.id, 25)
    backdate(app.store, queued.id, 72)  # non-terminal: must never archive

    status, body = req(port, "GET", "/api/state")
    assert status == 200
    state = json.loads(body)
    assert state["archive_threshold_h"] == 24.0
    assert [j["id"] for j in state["finished"]] == [fresh.id]
    assert [j["id"] for j in state["archived"]] == [old.id]
    assert [j["id"] for j in state["agents"]] == [fresh.id, queued.id]
    assert [j["id"] for j in state["archived_agents"]] == [old.id]

    status, body = req(port, "GET", "/archive")
    assert status == 200
    text = body.decode()
    assert "Archive" in text and old.name in text
    assert fresh.name not in text and queued.name not in text

    status, body = req(port, "GET", "/")
    text = body.decode()
    assert "Archive" in text  # nav link + control
    assert old.name not in text and fresh.name in text


def test_archive_threshold_post(client: tuple[OrchestratorApp, int]) -> None:
    app, port = client
    status, _ = req(port, "POST", "/action/archive-threshold", {"hours": "72"})
    assert status == 303
    assert app.archive_threshold_h() == 72.0


def test_state_hides_manually_archived_jobs(app: OrchestratorApp) -> None:
    job = finish(app.store, ml_job(app.store))
    assert app.store.set_archived([job.id]) == [job.id]
    state = app.state()
    assert job.id not in [j["id"] for j in state["finished"]]
    assert job.id in [j["id"] for j in state["archived"]]
    assert job.id not in [j["id"] for j in state["agents"]]
    assert job.id in [j["id"] for j in state["archived_agents"]]

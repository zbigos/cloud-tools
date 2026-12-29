"""An agent that was interrupted, cancelled or resumed."""

import json
from pathlib import Path

import pytest
from agent_helpers import FINAL, Agent, FakeSandbox, call

from orchestrator import ChatMessage, Job, JobStatus
from orchestrator.agent.backends import BackendReply
from orchestrator.agent.runtime import AgentRuntime
from orchestrator.cloudctl.main import main as cloudctl
from orchestrator.notifications import Router

TURN = call("report_status", message="working")


@pytest.fixture
def agent(tmp_path: Path) -> Agent:
    return Agent(tmp_path)


def _interrupt(agent: Agent, job: Job, *replies: str) -> None:
    """Run ``replies``, then die like a killed daemon: whatever was saved stays."""
    class Killed(BaseException):
        pass

    class Backend:
        def __init__(self) -> None:
            self.replies = list(replies)

        def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                     job_id: str | None = None) -> BackendReply:
            if not self.replies:
                raise Killed
            return BackendReply(self.replies.pop(0))

    with pytest.raises(Killed):
        AgentRuntime(agent.store, Router(agent.store), backend=Backend(), sandbox_factory=FakeSandbox,
                     agents_root=agent.root).run(job.id)
    assert agent.store.get_job(job.id).status is JobStatus.RUNNING


def _turns(agent: Agent, job: Job) -> list[int]:
    return [entry["turn"] for entry in agent.store.get_ml_context(job.id).state["trace"]]


def test_goes_on_from_the_last_saved_turn(agent: Agent) -> None:
    job = agent.job()
    _interrupt(agent, job, TURN, TURN)
    results, backend = agent.run(job)
    assert agent.store.get_job(job.id).status is JobStatus.SUCCEEDED
    assert len(backend.calls) == 1 and len(backend.calls[0]) == 6  # system, user, two actions with results
    assert _turns(agent, job) == [1, 2, 3]


def test_an_action_without_a_result_is_reported_as_interrupted(agent: Agent) -> None:
    job = agent.job()
    _interrupt(agent, job, call("spawn_cpu_job", spec={"shape": "s", "image": "i", "command": "c"}))
    context = agent.store.get_ml_context(job.id)
    context.messages.pop()  # the daemon died after the spawn, before the result was saved
    agent.store.set_ml_context(job.id, context)
    results, backend = agent.run(job)
    assert "Check before you repeat it" in results[0]["error"]
    assert [j["job_id"] for j in results[0]["jobs_you_started"]] == [c.id for c in agent.store.children(job.id)]
    assert backend.calls[0][-1].role == "tool" and len(agent.store.children(job.id)) == 1


def test_a_saved_final_answer_only_needs_wrapping_up(agent: Agent) -> None:
    job = agent.job()
    _interrupt(agent, job, TURN)
    agent.store.append_message(job.id, ChatMessage("assistant", '{"final": "all done"}'))
    _, backend = agent.run(job)
    assert backend.calls == [] and agent.store.get_job(job.id).status is JobStatus.SUCCEEDED
    assert agent.store.get_ml_context(job.id).summary == "all done"


def test_max_turns_counts_across_restarts_until_the_operator_resumes(agent: Agent) -> None:
    job = agent.job()
    agent.store.set_max_turns(job.id, 3)
    _interrupt(agent, job, TURN, TURN)
    _, backend = agent.run(job, TURN, TURN)
    assert len(backend.calls) == 1 and "max_turns" in (agent.store.get_job(job.id).error or "")

    assert cloudctl(["--db", str(agent.store.path), "resume", job.id]) == 0
    _, backend = agent.run(job, TURN, TURN)
    assert len(backend.calls) == 3 and agent.store.get_job(job.id).status is JobStatus.SUCCEEDED
    assert _turns(agent, job) == [1, 2, 3, 4, 5, 6]


def test_a_terminal_agent_does_not_ask_the_model(agent: Agent) -> None:
    job = agent.job()
    agent.store.update_status(job.id, JobStatus.CANCELLED)
    _, backend = agent.run(job)
    assert backend.calls == [] and agent.store.get_job(job.id).status is JobStatus.CANCELLED


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("reply", [call("write_file", path="late", content="x"), FINAL, "no JSON here"])
def test_a_reply_that_arrives_after_a_cancel_is_ignored(agent: Agent, reply: str, resumed: bool) -> None:
    job = agent.job()

    class Backend:
        def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                     job_id: str | None = None) -> BackendReply:
            agent.store.update_status(job.id, JobStatus.CANCELLED)
            if resumed:  # by the time the model answers, the job belongs to another run
                cloudctl(["--db", str(agent.store.path), "resume", job.id])
            return BackendReply(reply)

    AgentRuntime(agent.store, Router(agent.store), backend=Backend(), sandbox_factory=FakeSandbox,
                 agents_root=agent.root).run(job.id)
    assert agent.store.get_job(job.id).status is (JobStatus.QUEUED if resumed else JobStatus.CANCELLED)
    assert not (agent.workspace(job) / "late").exists()
    assert [m.role for m in agent.store.get_ml_context(job.id).messages] == ["system", "user"]


def test_a_context_from_an_older_version_continues_its_numbering(agent: Agent) -> None:
    job = agent.job()
    _interrupt(agent, job, TURN, TURN)
    context = agent.store.get_ml_context(job.id)
    del context.state["turns_used"]
    agent.store.set_ml_context(job.id, context)
    agent.run(job)
    assert _turns(agent, job) == [1, 2, 3]
    assert json.loads(agent.store.get_ml_context(job.id).messages[-1].content) == {"final": "done"}

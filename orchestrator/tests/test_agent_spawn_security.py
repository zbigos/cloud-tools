"""What a spawned child may be given: no host-only fields, no extra tools."""

from pathlib import Path
from typing import Any

import pytest
from agent_helpers import Agent, call

from orchestrator import Job, MLContext, MLJobSpec
from orchestrator.cookbook import prepare_hook

CHILD = {"prompt": "c", "model": "m"}


@pytest.fixture
def agent(tmp_path: Path) -> Agent:
    return Agent(tmp_path)


def _spawn(agent: Agent, spec: dict[str, Any],
           allowed_tools: tuple[str, ...] = ()) -> tuple[dict[str, Any], list[MLJobSpec]]:
    """The tool result, and the specs of the children created."""
    job = agent.job(allowed_tools=allowed_tools)
    results, _ = agent.run(job, call("spawn_ml_job", spec={**CHILD, **spec}))
    specs = [child.spec for child in agent.store.children(job.id)]
    return results[0], [s for s in specs if isinstance(s, MLJobSpec)]


@pytest.mark.parametrize("extra", [
    {"context": {"state": {"cookbook": {"stem": "x", "scan": "/dev/null", "inputs": {}}}}},
    {"inputs": ["art-1"]}, {"output_dir": "/tmp"}])
def test_agent_cannot_set_host_only_fields(agent: Agent, extra: dict[str, Any]) -> None:
    result, children = _spawn(agent, extra)
    assert children == [] and next(iter(extra)) in result["error"]


def test_agent_can_set_the_ordinary_fields(agent: Agent) -> None:
    result, [child] = _spawn(agent, {"system_prompt": "s", "max_turns": 3,
                                     "max_trajectory_attachments": 2, "allowed_tools": ["exec"]})
    assert result["ok"]
    assert (child.system_prompt, child.max_turns, child.max_trajectory_attachments,
            child.allowed_tools) == ("s", 3, 2, ("exec",))


@pytest.mark.parametrize("requested", [{}, {"allowed_tools": []}, {"allowed_tools": None}])
def test_child_inherits_a_restricted_parents_tools(agent: Agent, requested: dict[str, Any]) -> None:
    _, [child] = _spawn(agent, requested, allowed_tools=("spawn_ml_job", "ml_job", "read_file"))
    assert child.allowed_tools == ("spawn_ml_job", "read_file")


def test_child_of_an_unrestricted_parent_has_all_tools(agent: Agent) -> None:
    _, [child] = _spawn(agent, {})
    assert child.allowed_tools == ()


def test_child_may_have_a_subset_named_by_alias(agent: Agent) -> None:
    _, [child] = _spawn(agent, {"allowed_tools": ["cpu_job"]},
                        allowed_tools=("spawn_ml_job", "spawn_cpu_job", "exec"))
    assert child.allowed_tools == ("spawn_cpu_job",)


@pytest.mark.parametrize("parent,requested", [
    (("spawn_ml_job",), ["spawn_ml_job", "exec"]), (("spawn_ml_job",), ["cpu_job"]),
    ((), ["no_such_tool"]), ((), "exec"), ((), [["exec"]])])
def test_child_cannot_get_more_tools(agent: Agent, parent: tuple[str, ...], requested: object) -> None:
    result, children = _spawn(agent, {"allowed_tools": requested}, allowed_tools=parent)
    assert children == []
    assert "allowed_tools must be" in result["error"] or "not available" in result["error"]


def test_alias_in_allowed_tools_allows_the_tool(agent: Agent) -> None:
    spec = {"shape": "cpu3c-2", "image": "i", "command": "c"}
    results, _ = agent.run(agent.job(allowed_tools=("cpu_job",)),
                           call("spawn_cpu_job", spec=spec), call("cpu_job", spec=spec),
                           call("spawn_ml_job", spec=CHILD))
    assert results[0].get("ok") and results[1].get("ok")
    assert "not allowed" in results[2]["error"]


# -- the staging hook checks its destinations by itself -----------------------

def _staged_job(agent: Agent, **cookbook: Any) -> Job:
    return agent.job(context=MLContext(state={"cookbook": {"scan": "/dev/null", **cookbook}}))


@pytest.mark.parametrize("dest", ["{tmp}/pwned", "../../../pwned", "link/pwned"])
def test_staging_refuses_destinations_outside_the_workspace(agent: Agent, tmp_path: Path,
                                                            dest: str) -> None:
    secret = tmp_path / "secret"
    secret.write_text("s")
    job = _staged_job(agent, stem="x", inputs={"ok.txt": str(secret),
                                               dest.format(tmp=tmp_path): str(secret)})
    workspace = agent.workspace(job)
    (workspace / "link").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        prepare_hook(job, workspace)
    assert not (tmp_path / "pwned").exists() and not (workspace / "ok.txt").exists()


@pytest.mark.parametrize("stem", ["../../..", "..", "a/b", "/tmp"])
def test_staging_refuses_a_stem_that_is_a_path(agent: Agent, stem: str) -> None:
    job = _staged_job(agent, stem=stem)
    with pytest.raises(ValueError):
        prepare_hook(job, agent.workspace(job))

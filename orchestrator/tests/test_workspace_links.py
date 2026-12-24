"""Host-side reads and writes in a workspace never follow a symlink out of it."""

from pathlib import Path
from typing import Any

import pytest
from agent_helpers import Agent, Prepare, call

from orchestrator import Job
from orchestrator.agent.runtime import StageContext


@pytest.fixture
def agent(tmp_path: Path) -> Agent:
    return Agent(tmp_path)


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    path = tmp_path / "outside"
    path.mkdir()
    (path / "secret").write_text("SECRET")
    return path


def test_child_outputs_are_collected_without_symlinks(agent: Agent, outside: Path) -> None:
    parent = agent.job()
    child = agent.job(parent=parent)
    agent.run(child, call("exec", command=f"echo ok > a; ln -s {outside}/secret b; ln -s {outside} c; "
                                          "mkfifo d; mkdir children; echo x > children/e"))
    collected = agent.workspace(parent) / "children" / child.id
    assert [p.name for p in collected.iterdir()] == ["a"]


def test_parent_cannot_redirect_its_childs_outputs(agent: Agent, outside: Path) -> None:
    parent = agent.job()
    child = agent.job(parent=parent)
    (agent.workspace(parent) / "children").symlink_to(outside)
    agent.run(child, call("write_file", path="a", content="x"))
    assert [p.name for p in outside.iterdir()] == ["secret"]


def test_image_swapped_for_a_symlink_is_not_sent(agent: Agent, outside: Path) -> None:
    _, backend = agent.run(
        agent.job(), call("exec", command="echo pixels > a.png"), call("read_image", path="a.png"),
        call("exec", command=f"ln -sf {outside}/secret a.png"))
    before, after = ([m for m in messages if "[image: a.png]" in m.content][0]
                     for messages in backend.calls[2:4])
    assert before.images[0]["url"].startswith("data:image/png;base64,")
    assert after.images == () and "unavailable" in after.content


@pytest.mark.parametrize("args", [{}, {"dump_to": "traces/x"}])
def test_read_trace_does_not_write_through_a_symlink(agent: Agent, outside: Path,
                                                     args: dict[str, str]) -> None:
    other = agent.job()
    results, _ = agent.run(agent.job(), call("exec", command=f"ln -s {outside} traces"),
                           call("read_trace", job_id=other.id, **args))
    assert [p.name for p in outside.iterdir()] == ["secret"]
    assert "escapes" in results[1]["error"]


def test_read_trace_still_writes_its_dump(agent: Agent) -> None:
    other, job = agent.job(), agent.job()
    results, _ = agent.run(job, call("read_trace", job_id=other.id))
    assert results[0]["path"] == f"traces/{other.id}.json"
    assert (agent.workspace(job) / results[0]["path"]).is_file()


def test_fifos_are_refused_instead_of_blocking_the_daemon(agent: Agent) -> None:
    job = agent.job()
    results, _ = agent.run(job, call("exec", command="mkfifo pipe"),
                           call("spawn_ml_job", spec={"model": "m"}, prompt_file="pipe"),
                           call("write_file", path="pipe", content="x"))
    assert "no such file" in results[1]["error"] and "not a regular file" in results[2]["error"]


# -- toolkit scripts open files by themselves, outside the sandbox ------------

BOX = {"x0": 0, "y0": 0, "x1": 1, "y1": 1}


@pytest.fixture
def staged(tmp_path: Path) -> Prepare:
    """A stage whose crop.py writes ``<out-dir>/<name>.jpg`` like the real one."""
    (tmp_path / "toolkit").mkdir()
    (tmp_path / "toolkit" / "crop.py").write_text(
        "import os, sys\n"
        "a = sys.argv\n"
        "out = a[a.index('--out-dir') + 1]\n"
        "name = a[a.index('--name') + 1] if '--name' in a else a[a.index('--spec') + 1].split(':')[0]\n"
        "os.makedirs(out, exist_ok=True)\n"
        "open(os.path.join(out, name + '.jpg'), 'w').write('x')\n")

    def prepare(job: Job, workspace: Path) -> StageContext:
        return StageContext(toolkit=tmp_path / "toolkit", scan=tmp_path / "scan.png", stem="s")
    return prepare


@pytest.mark.parametrize("batch", [False, True])
def test_crop_name_cannot_be_a_path(agent: Agent, outside: Path, staged: Prepare, batch: bool) -> None:
    crop: dict[str, Any] = {"name": f"{outside}/pwned", **BOX}
    results, _ = agent.run(agent.job(), call("crop", **({"specs": [crop]} if batch else crop)),
                           prepare=staged)
    assert not (outside / "pwned.jpg").exists()
    assert "plain file name" in results[0]["error"]


def test_crop_refuses_a_workspace_with_an_escaping_link(agent: Agent, outside: Path,
                                                        staged: Prepare) -> None:
    link = f"mkdir -p work/s/crops; ln -s {outside}/pwned work/s/crops/a.jpg"
    results, _ = agent.run(
        agent.job(), call("exec", command=link), call("crop", name="a", **BOX),
        call("exec", command="rm work/s/crops/a.jpg"), call("crop", name="a", **BOX), prepare=staged)
    assert not (outside / "pwned").exists()
    assert "work/s/crops/a.jpg" in results[1]["error"] and results[3]["ok"]

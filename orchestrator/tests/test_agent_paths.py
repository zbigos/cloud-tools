"""``/workspace/x``, ``./x`` and ``x`` are one file for every tool."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_helpers import Agent, call
from orchestrator import CPUJobSpec, MLJobSpec
from orchestrator.paths import guest_relative, resolve_guest


@pytest.mark.parametrize(("path", "expected"), [
    ("a.txt", "a.txt"), ("./a.txt", "a.txt"), ("/workspace/a.txt", "a.txt"),
    ("/workspace//out/./a", "out/a"), ("/workspace", "."), ("/workspace/", "."), ("out/../a", "a")])
def test_names_are_tidied(tmp_path: Path, path: str, expected: str) -> None:
    assert guest_relative(path) == expected
    assert resolve_guest(tmp_path, path) == (tmp_path.resolve() / expected, expected)


@pytest.mark.parametrize("path", [
    "/etc/passwd", "/workspace2/a", "/workspace/../etc/passwd", "../a", "/workspace/link/a", "", None, 3])
def test_other_places_stay_refused(tmp_path: Path, path: object) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "link").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        resolve_guest(root, path)


def test_checks_that_compare_paths_see_one_file(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from PIL import Image

    agent = Agent(tmp_path)
    job = agent.job()
    Image.new("RGB", (4, 4)).save(agent.workspace(job) / "a.png")
    results, backend = agent.run(
        job,
        call("write_file", path="/workspace/out/t.json", content="{}"),
        call("read_file", path="./out/t.json"),
        call("validate", path="out/t.json"),
        call("read_image", path="/workspace/a.png", slot=1),
        call("read_image", path="./a.png", slot=1),
        call("write_file", path="out/t.json", content="[]"),
        call("validate", path="/workspace/out/t.json"))
    assert results[0]["path"] == results[1]["path"] == "out/t.json"
    assert "staged toolkit" in results[2]["error"]  # past the read-back gate
    assert results[3]["ok"] and results[4]["note"] == "already in the pool; no change"
    assert "read-back gate" in results[6]["error"]  # the last write counts, whatever its spelling
    assert [m.images[0]["path"] for m in backend.calls[-1] if m.images and "path" in m.images[0]] == []
    assert sum(len(m.images) for m in backend.calls[-1]) == 1


def test_spawn_tools_accept_the_mount_point(tmp_path: Path) -> None:
    agent = Agent(tmp_path)
    job = agent.job()
    agent.workspace(job).joinpath("p.txt").write_text("draw")
    cpu = {"shape": "cpu3c-2", "image": "i", "command": "c", "upload": "/workspace",
           "downloads": [{"remote": "r", "local": "/workspace/out/r"}]}
    results, _ = agent.run(
        job, call("spawn_cpu_job", spec=cpu),
        call("spawn_ml_job", prompt_file="/workspace/p.txt", spec={"model": "m"}),
        call("spawn_cpu_job", spec={**cpu, "upload": "/etc"}))
    assert results[0]["ok"] and results[1]["ok"] and "error" in results[2]
    first, second = (agent.store.get_job(r["job_id"]).spec for r in results[:2])
    assert isinstance(first, CPUJobSpec) and isinstance(second, MLJobSpec)
    assert first.upload is not None and (Path(first.upload) / "p.txt").read_text() == "draw"
    assert first.downloads[0].local.endswith("/0/out/r")
    assert second.prompt == "draw"

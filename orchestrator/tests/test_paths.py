"""Paths and copies stay inside their root, whatever symlinks are planted there."""

import os
from pathlib import Path

import pytest

from orchestrator.paths import find_escaping_link, is_plain_name, resolve_inside, safe_copy_tree

Dirs = tuple[Path, Path, Path]


@pytest.fixture
def dirs(tmp_path: Path) -> Dirs:
    for name in ("src", "root", "outside"):
        (tmp_path / name).mkdir()
    (tmp_path / "outside" / "secret").write_text("SECRET")
    return tmp_path / "src", tmp_path / "root", tmp_path / "outside"


def test_resolve_inside_accepts_paths_that_stay_inside(dirs: Dirs) -> None:
    _, root, _ = dirs
    (root / "real").mkdir()
    (root / "alias").symlink_to("real")
    assert resolve_inside(root, ".") == root
    assert resolve_inside(root, "a/../b") == root / "b"
    assert resolve_inside(root, "alias/x") == root / "real" / "x"


@pytest.mark.parametrize("rel", ["/etc/passwd", "../outside/secret", "a/../../outside",
                                 "link/secret", "link", "", "  ", None, 3, "a\0b"])
def test_resolve_inside_rejects_the_rest(dirs: Dirs, rel: object) -> None:
    _, root, outside = dirs
    (root / "link").symlink_to(outside)
    with pytest.raises(ValueError):
        resolve_inside(root, rel)


def test_is_plain_name() -> None:
    assert is_plain_name("line_01") and is_plain_name("..x")
    assert not any(is_plain_name(n) for n in ("", ".", "..", "a/b", "/a", "a\0"))


def test_find_escaping_link(dirs: Dirs) -> None:
    _, root, outside = dirs
    (root / "a").mkdir()
    (root / "a" / "inside").symlink_to("../b")
    assert find_escaping_link(root) is None
    (root / "a" / "out").symlink_to(outside)
    assert find_escaping_link(root) == "a/out"


def test_copy_takes_regular_files_only(dirs: Dirs) -> None:
    src, root, outside = dirs
    (src / "sub" / "empty").mkdir(parents=True)
    (src / "sub" / "run.sh").write_text("hi")
    (src / "sub" / "run.sh").chmod(0o4755)
    (src / "link").symlink_to(outside / "secret")
    (src / "sub" / "dirlink").symlink_to(outside)
    os.mkfifo(src / "pipe")
    assert safe_copy_tree(src, root, "a/b") == ["link", "pipe", "sub/dirlink"]
    assert sorted(str(p.relative_to(root / "a/b")) for p in (root / "a/b").rglob("*")) \
        == ["sub", "sub/empty", "sub/run.sh"]
    assert (root / "a/b/sub/run.sh").stat().st_mode & 0o7777 == 0o755


def test_copy_skip_patterns_match_relative_paths(dirs: Dirs) -> None:
    src, root, _ = dirs
    for name in ("children/x", "keep/children/x", "keep/y.pyc"):
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_text("")
    safe_copy_tree(src, root, skip=("children", "*.pyc"))
    assert [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()] == ["keep/children/x"]


def test_copy_single_file(dirs: Dirs) -> None:
    src, root, _ = dirs
    (src / "f").write_text("new")
    safe_copy_tree(src / "f", root, "x/g")
    assert (root / "x/g").read_text() == "new"


def test_copy_refuses_symlinked_source(dirs: Dirs) -> None:
    src, root, outside = dirs
    (src / "l").symlink_to(outside)
    with pytest.raises(ValueError):
        safe_copy_tree(src / "l", root, "x")


@pytest.mark.parametrize("rel", ["/abs", "../up", "a/../../up"])
def test_copy_refuses_bad_destination(dirs: Dirs, rel: str) -> None:
    src, root, _ = dirs
    with pytest.raises(ValueError):
        safe_copy_tree(src, root, rel)


def test_copy_never_writes_through_a_symlink(dirs: Dirs) -> None:
    src, root, outside = dirs
    (src / "sub").mkdir()
    (src / "sub" / "secret").write_text("overwritten")
    (root / "d").symlink_to(outside)          # on the way to the destination
    with pytest.raises(OSError):
        safe_copy_tree(src / "sub", root, "d")
    (root / "sub").symlink_to(outside)        # inside the copied tree
    with pytest.raises(OSError):
        safe_copy_tree(src, root)
    (root / "e").mkdir()                      # at the file itself: the link is replaced
    (root / "e" / "secret").symlink_to(outside / "secret")
    safe_copy_tree(src / "sub", root, "e")
    assert (root / "e" / "secret").read_text() == "overwritten"
    assert (outside / "secret").read_text() == "SECRET"
    assert not list(root.rglob(".copy-*"))


def test_directory_swapped_for_a_symlink_mid_copy(dirs: Dirs, monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent wins the race: right after ``root/d`` is made, it becomes a link."""
    src, root, outside = dirs
    (src / "planted").write_text("x")
    real_mkdir = os.mkdir

    def mkdir_then_swap(path: str | Path, mode: int = 0o777, *, dir_fd: int | None = None) -> None:
        real_mkdir(path, mode, dir_fd=dir_fd)
        (root / "d").rmdir()
        (root / "d").symlink_to(outside)

    monkeypatch.setattr(os, "mkdir", mkdir_then_swap)
    with pytest.raises(OSError):
        safe_copy_tree(src, root, "d")
    assert not (outside / "planted").exists()


def test_copy_stops_at_a_depth_limit(dirs: Dirs) -> None:
    src, root, _ = dirs
    (src / "/".join(["d"] * 100)).mkdir(parents=True)
    assert len(safe_copy_tree(src, root)) == 1

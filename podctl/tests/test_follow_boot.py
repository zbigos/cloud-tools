"""Following a pod's boot log."""

from pathlib import Path

import pytest

from podctl.serving import boot
from podctl.ssh import SSHTarget


def test_follow_boot_handles_progress_bars(monkeypatch: pytest.MonkeyPatch) -> None:
    """curl/tqdm redraw one line with \\r; the follower must count lines the way
    `tail -n` does (\\n only) and keep showing the bar's latest state."""
    log = ["phase a\n", "0 14.6G 0%\r1 14.6G 1%\r2 14.6G 2%"]  # bar still running
    phase = ["downloading"]
    asked: list[int] = []

    def fake_ssh(t: SSHTarget, cmd: str) -> tuple[int, str]:
        start = int(cmd.split("tail -n +")[1].split()[0])
        asked.append(start)
        text = "".join(log)
        body = "\n".join(text.split("\n")[start - 1:])
        return 0, body + "@@PHASE@@\n" + phase[0] + "\n"

    said: list[str] = []

    def finish() -> None:
        log[1] += "\r100 14.6G 100%\n"
        log.append("ready line\n")
        phase[0] = "ready"

    polls = iter([
        lambda: None,
        lambda: log.__setitem__(1, log[1] + "\r50 14.6G 50%"),
        finish,
    ])
    monkeypatch.setattr(boot, "_ssh_out", fake_ssh)
    monkeypatch.setattr(boot.time, "sleep", lambda s: next(polls)())
    assert boot.follow_boot(SSHTarget("host", 22, "root", Path("key"), "pod"), timeout=60, say=said.append) == "ready"
    assert said == ["  | phase a", "  | 2 14.6G 2%", "  | 50 14.6G 50%", "  | 100 14.6G 100%", "  | ready line"]
    assert asked == [1, 2, 2, 2]  # unfinished bar line is re-read until it ends, never skipped

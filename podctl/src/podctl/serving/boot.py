"""Following a pod while it boots: its phase, and its log as it grows."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable

from ..ssh import SSHTarget


def _ssh_out(t: SSHTarget, cmd: str) -> tuple[int, str]:
    """(exit code, stdout) of a command on the pod."""
    r = subprocess.run(t.base_args() + [cmd], capture_output=True, text=True)
    return r.returncode, r.stdout


def phase(t: SSHTarget) -> str:
    """What the boot script is doing: ``ready``, ``failed: ...``, a step in between, ``booting`` before
    it has written anything, or ``unreachable`` if ssh fails."""
    rc, out = _ssh_out(t, "cat /run/podctl-phase 2>/dev/null || echo booting")
    return out.strip() if rc == 0 else "unreachable"


def _latest_redraw(line: str) -> str:
    """What a terminal would show for a line that was redrawn with \\r."""
    return next((seg for seg in reversed(line.split("\r")) if seg.strip()), "")


def follow_boot(t: SSHTarget, *, timeout: float, say: Callable[[str], None], interval: float = 10) -> str:
    """Stream new log lines until phase is ready/failed. Returns the final phase."""
    seen = 0             # complete (\n-terminated) lines already shown; tail -n counts the same way
    last_partial = None  # progress bars (curl, hf/tqdm) redraw one unfinished line with \r
    deadline = time.monotonic() + timeout
    while True:
        rc, out = _ssh_out(t, f"tail -n +{seen + 1} /var/log/podctl-serve.log 2>/dev/null; "
                              f"echo '@@PHASE@@'; cat /run/podctl-phase 2>/dev/null")
        if rc == 0 and "@@PHASE@@" in out:
            logpart, ph = out.split("@@PHASE@@\n", 1) if "@@PHASE@@\n" in out else (out, "")
            # split on \n only: str.splitlines() also splits on \r, which overcounts and
            # makes the next tail skip past real lines
            lines = logpart.split("\n")
            partial = _latest_redraw(lines.pop())  # unfinished last line; re-read next poll
            seen += len(lines)
            shown = [x for x in map(_latest_redraw, lines) if x]
            if partial and partial != last_partial:
                shown.append(partial)
            last_partial = partial
            for ln in shown[-20:]:  # engines are chatty; don't flood
                say("  | " + ln[:200])
            ph = ph.strip()
            if ph == "ready" or ph.startswith("failed"):
                return ph
        if time.monotonic() > deadline:
            return "timeout"
        time.sleep(interval)

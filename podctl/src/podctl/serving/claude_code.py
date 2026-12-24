"""Run Claude Code against a model pod: its settings, and the child process.

The settings go in twice, as environment variables and as a ``--settings``
file, because an ``env`` block in the user's own settings beats the shell.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import FrameType

INSTALL_DOCS = "https://code.claude.com/docs"

# Any of these would send Claude Code somewhere else, or with another key.
REMOVED = ("ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
_MODEL_VARS = ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
               "ANTHROPIC_DEFAULT_OPUS_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL")
_PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")


def default_max_output(context: int) -> int:
    """Claude Code's own default for unknown models is 32000, too much for a small context."""
    return max(4096, min(32000, context // 8))


def claude_settings(port: int, model: str, *, api_key: str | None, context: int,
                    max_output: int | None = None) -> dict[str, str]:
    """The variables that point Claude Code at ``127.0.0.1:port``."""
    return {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
        "ANTHROPIC_AUTH_TOKEN": api_key or "dummy",
        **dict.fromkeys(_MODEL_VARS, model),
        # Without this, Claude Code assumes 1M tokens for a model it doesn't know.
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(context),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_output or default_max_output(context)),
        # Before v2.1.181 this header changed per request and broke llama.cpp's prompt cache.
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    }


def child_environment(settings: Mapping[str, str], base: Mapping[str, str]) -> dict[str, str]:
    """``base`` with ``settings`` on top, without the variables that would send Claude Code elsewhere.
    If a proxy is set, 127.0.0.1 is exempt from it."""
    env = {k: v for k, v in base.items() if k not in REMOVED}
    env.update(settings)
    if any(env.get(name) for name in _PROXY_VARS):  # a corporate proxy can't reach our localhost
        bypass = ",".join(filter(None, [env.get("NO_PROXY") or env.get("no_proxy"), "127.0.0.1"]))
        env["NO_PROXY"] = env["no_proxy"] = bypass
    return env


def export_lines(settings: Mapping[str, str]) -> str:
    """Shell code for ``eval "$(podctl model claude ID --print-env)"``."""
    return "\n".join([f"unset {' '.join(REMOVED)}",
                      *(f"export {name}={shlex.quote(value)}" for name, value in settings.items())])


@contextmanager
def settings_file(settings: Mapping[str, str]) -> Iterator[Path]:
    """A 0600 file for ``claude --settings``, removed afterwards. It can hold the
    pod's API key, which must not appear on a command line."""
    fd, name = tempfile.mkstemp(prefix="podctl-claude-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"env": dict(settings)}, f)
        yield Path(name)
    finally:
        Path(name).unlink(missing_ok=True)


def _ignore(signum: int, frame: FrameType | None) -> None:
    """Not SIG_IGN, because the child would inherit that."""


@contextmanager
def _leave_ctrl_c_to_claude() -> Iterator[None]:
    """The terminal sends Ctrl-C to podctl as well, which has to outlive it."""
    previous = {sig: signal.signal(sig, _ignore) for sig in (signal.SIGINT, signal.SIGQUIT)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run_claude(claude: str, args: Sequence[str], settings: Mapping[str, str]) -> int:
    """Run claude on this terminal until it exits. Returns a shell-style exit code."""
    env = child_environment(settings, os.environ)
    with _leave_ctrl_c_to_claude(), settings_file(settings) as path:
        proc = subprocess.Popen([claude, "--settings", str(path), *args], env=env)
        try:
            code = proc.wait()
        finally:
            if proc.poll() is None:  # podctl itself is being terminated
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return code if code >= 0 else 128 - code

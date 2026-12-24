"""`podctl model ask`: reply cap and the hint when it is hit."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from podctl.serving import ask as asking
from podctl.ssh import SSHTarget


def test_ask_reports_token_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SSHTarget, "base_args", lambda self: ["ssh", "x"])
    pod = SSHTarget("host", 22, "root", Path("key"), "pod")
    sent: dict[str, Any] = {}

    def fake_run(args: list[str], input: str, capture_output: bool, text: bool) -> "subprocess.CompletedProcess[str]":
        sent["body"] = json.loads(input)
        out = {"choices": [{"finish_reason": "length",
                            "message": {"content": "", "reasoning_content": "Should we include type hints?"}}]}
        return subprocess.CompletedProcess(args, 0, json.dumps(out), "")

    monkeypatch.setattr(asking.subprocess, "run", fake_run)
    out = asking.ask(pod, "m", "hi", api_key=None)
    assert sent["body"]["max_tokens"] == asking.ASK_MAX_TOKENS
    assert out.startswith("[reasoning]\nShould we include type hints?\n[answer]\n")
    assert "hit the 8192-token limit while still reasoning" in out

    def fine(args: list[str], input: str, capture_output: bool, text: bool) -> "subprocess.CompletedProcess[str]":
        out = {"choices": [{"finish_reason": "stop", "message": {"content": "hello"}}]}
        return subprocess.CompletedProcess(args, 0, json.dumps(out), "")

    monkeypatch.setattr(asking.subprocess, "run", fine)
    assert asking.ask(pod, "m", "hi", api_key=None, max_tokens=10) == "hello"

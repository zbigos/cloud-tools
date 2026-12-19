"""`podctl model ask`: reply cap and the hint when it is hit."""

import json
import subprocess

from podctl import serve


def test_ask_reports_token_limit(monkeypatch):
    class T:
        def base_args(self):
            return ["ssh", "x"]

    sent = {}

    def fake_run(args, input, capture_output, text):
        sent["body"] = json.loads(input)
        out = {"choices": [{"finish_reason": "length",
                            "message": {"content": "", "reasoning_content": "Should we include type hints?"}}]}
        return subprocess.CompletedProcess(args, 0, json.dumps(out), "")

    monkeypatch.setattr(serve.subprocess, "run", fake_run)
    out = serve.ask(T(), "m", "hi", api_key=None)
    assert sent["body"]["max_tokens"] == serve.ASK_MAX_TOKENS
    assert out.startswith("[reasoning]\nShould we include type hints?\n[answer]\n")
    assert "hit the 8192-token limit while still reasoning" in out

    def fine(args, input, capture_output, text):
        out = {"choices": [{"finish_reason": "stop", "message": {"content": "hello"}}]}
        return subprocess.CompletedProcess(args, 0, json.dumps(out), "")

    monkeypatch.setattr(serve.subprocess, "run", fine)
    assert serve.ask(T(), "m", "hi", api_key=None, max_tokens=10) == "hello"

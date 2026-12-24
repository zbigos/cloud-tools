"""HttpChatBackend: what it sends, what it retries, and odd answers."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from typing import Any

import pytest

from orchestrator.agent_backends import HttpChatBackend
from orchestrator.cli import build_parser
from orchestrator.ml import ChatMessage

HI = [ChatMessage("user", "hi")]


class Server:
    """Stands in for urlopen: raises or returns the scripted answers in turn."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *answers: Exception | dict[str, Any]) -> None:
        self.answers = list(answers)
        self.requests: list[dict[str, Any]] = []
        monkeypatch.setattr(urllib.request, "urlopen", self.urlopen)
        monkeypatch.setattr("orchestrator.agent_backends.time.sleep", lambda s: None)

    def urlopen(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        assert isinstance(request.data, bytes)
        self.requests.append(json.loads(request.data))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(json.dumps({"choices": [{"message": answer}]}).encode())


@pytest.mark.parametrize("timeout", [TimeoutError("read"), urllib.error.URLError(TimeoutError("connect"))])
def test_a_timeout_is_retried_once(monkeypatch: pytest.MonkeyPatch, timeout: Exception) -> None:
    server = Server(monkeypatch, timeout, {"content": "ok"})
    assert HttpChatBackend("http://x").complete(HI).content == "ok"
    server = Server(monkeypatch, timeout, timeout, {"content": "too late"})
    with pytest.raises(RuntimeError, match="no answer within 900s, 2 times"):
        HttpChatBackend("http://x").complete(HI)
    assert len(server.requests) == 2


def test_a_dropped_connection_is_still_tried_three_times(monkeypatch: pytest.MonkeyPatch) -> None:
    server = Server(monkeypatch, ConnectionResetError(), ConnectionResetError(), {"content": "ok"})
    assert HttpChatBackend("http://x").complete(HI).content == "ok"
    assert len(server.requests) == 3


def test_null_content_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    Server(monkeypatch, {"content": None, "reasoning_content": "hm"})
    reply = HttpChatBackend("http://x").complete(HI)
    assert reply.content == "" and reply.reasoning == "hm"


def test_temperature_is_only_sent_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    server = Server(monkeypatch, {"content": "a"}, {"content": "b"})
    HttpChatBackend("http://x").complete(HI)
    HttpChatBackend("http://x", temperature=0.0).complete(HI)
    assert "temperature" not in server.requests[0] and server.requests[1]["temperature"] == 0.0


def test_the_daemon_flag_defaults_to_the_servers_setting() -> None:
    assert build_parser().parse_args([]).agent_temperature is None
    assert build_parser().parse_args(["--agent-temperature", "0.2"]).agent_temperature == 0.2

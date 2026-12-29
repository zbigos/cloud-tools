"""The model behind an agent: an HTTP endpoint, or canned replies for tests."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..ml import ChatMessage


@dataclass
class BackendReply:
    """One model turn: the raw reply text plus any reasoning the server
    reported separately (``reasoning_content`` / ``reasoning`` fields).

    With ``reasoning_format: "none"`` the reasoning is inline in
    ``content`` instead, and ``reasoning`` stays ``None``. The server's
    ``usage`` block, when present, gives the *real* prompt/completion
    token counts -- the runtime records all of it in the job's
    persisted trace (see ``turn_log.py``) so a run can
    be inspected after the fact from the database alone.
    """

    content: str
    reasoning: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ChatBackend(Protocol):
    """Anything that can answer a conversation. An exception from it fails the job."""

    def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                 job_id: str | None = None) -> BackendReply:
        """Return the model's raw reply for the given conversation."""
        ...


def _usage_int(usage: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _wire_message(message: ChatMessage) -> dict[str, Any]:
    """One message as sent over HTTP.

    Plain messages keep the simple ``content`` string. Messages with
    images send OpenAI-style content parts (text first, then one
    ``image_url`` part per image). Images must already be in wire form
    (``{"url": "data:...", "media_type": ...}``); the runtime resolves
    stored path references before calling the backend.
    """
    wire: dict[str, Any] = {"role": message.role}
    if message.name:
        wire["name"] = message.name
    if message.tool_call_id:
        wire["tool_call_id"] = message.tool_call_id
    if not message.images:
        wire["content"] = message.content
        return wire
    parts: list[dict[str, Any]] = []
    if message.content:
        parts.append({"type": "text", "text": message.content})
    for image in message.images:
        if "url" not in image:
            raise RuntimeError(
                f"image not resolved to a data URI before sending: {image!r}")
        parts.append({"type": "image_url",
                      "image_url": {"url": image["url"]}})
    wire["content"] = parts
    return wire


# Waits before the second and third attempt. A dropped connection or a 5xx is
# cheap to repeat; the tunnel and the GPU server do both under parallel load.
RETRY_DELAYS_S = (2.0, 6.0)
# A timeout is not: the server spent the whole timeout generating.
MAX_TIMEOUTS = 2


def _is_timeout(error: Exception) -> bool:
    """A read times out as TimeoutError, a connect as URLError around one."""
    return isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError)


@dataclass
class HttpChatBackend:
    """OpenAI-compatible chat completions (llama-server, vLLM, ...)."""

    base_url: str            # e.g. http://127.0.0.1:8088 (podctl model tunnel)
    api_key: str | None = None
    # Generous on purpose: with reasoning_format="none" the reasoning
    # lives inside the reply, so max_tokens must cover pondering *and*
    # the action (a band read + a write chunk). Chunked vs one-shot
    # writes cost the same history bytes, so the ceiling is not a
    # chunking discipline. timeout_s must cover a full max_tokens
    # generation, or a long-but-good reply becomes a timeout retry.
    timeout_s: float = 900.0
    # None leaves it to the server, whose preset has the model's own sampling
    # settings. A value here overrides the preset.
    temperature: float | None = None
    max_tokens: int = 32768
    # llama-server's native reasoning parser (the default) 500s with
    # "does not match the expected peg-native format" when a reasoning
    # model's generation doesn't follow its chat-template channel
    # structure -- reliably so on long tasks. Asking for raw text and
    # extracting the JSON ourselves (see protocol.py) sidesteps it.
    reasoning_format: str | None = "none"

    def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                 job_id: str | None = None) -> BackendReply:
        """Send the conversation, with images as data URIs. Blocks for as long as the model takes.

        A dropped connection, a 5xx or a body that isn't JSON is tried three times, a timeout twice. Then, and on
        a 4xx or an answer without a message, it raises ``RuntimeError``.
        """
        payload: dict[str, Any] = {
            "model": model or "glimmer-1.5",
            # Tool results must carry their name: llama.cpp's chat template
            # rejects a tool message with neither a name nor a tool_call_id.
            "messages": [_wire_message(m) for m in messages],
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_format is not None:
            payload["reasoning_format"] = self.reasoning_format
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if job_id:
            headers["X-Orchestrator-Job-Id"] = job_id
        return _parse_body(self._post(urllib.request.Request(
            self.base_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(payload).encode(), headers=headers, method="POST")))

    def _post(self, request: urllib.request.Request) -> Any:
        """The decoded response body, after retries where they can help."""
        delays = iter(RETRY_DELAYS_S)
        timeouts = 0
        while True:
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    return json.loads(response.read().decode())
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                delay = next(delays, None) if e.code >= 500 else None
                if delay is None:
                    raise RuntimeError(f"chat backend HTTP {e.code}: {detail}") from e
            except ValueError as e:  # a proxy's error page, or half an answer
                delay = next(delays, None)
                if delay is None:
                    raise RuntimeError(f"chat backend at {self.base_url} did not answer with JSON: {e}") from e
            except (urllib.error.URLError, http.client.HTTPException, ConnectionError,
                    TimeoutError) as e:
                timeouts += _is_timeout(e)
                if timeouts >= MAX_TIMEOUTS:
                    raise RuntimeError(f"chat backend at {self.base_url} gave no answer within "
                                       f"{self.timeout_s:.0f}s, {timeouts} times") from e
                delay = next(delays, None)
                if delay is None:
                    raise RuntimeError(f"chat backend unreachable at {self.base_url}: {e}") from e
            time.sleep(delay)


def _parse_body(body: Any) -> BackendReply:
    try:
        message = body["choices"][0]["message"]
        content = message["content"]
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        usage = body.get("usage")
    except (AttributeError, KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"unexpected chat backend response: {str(body)[:300]!r}") from e
    if not isinstance(usage, dict):
        usage = {}
    return BackendReply(
        content="" if content is None else str(content),
        reasoning=str(reasoning) if reasoning else None,
        prompt_tokens=_usage_int(usage, "prompt_tokens", "input_tokens"),
        completion_tokens=_usage_int(usage, "completion_tokens", "output_tokens"))


@dataclass
class ScriptedBackend:
    """Replays canned replies in order; for tests and local demos."""

    replies: list[str]
    calls: list[list[ChatMessage]] = field(default_factory=list)
    _index: int = field(default=0, repr=False)

    def complete(self, messages: list[ChatMessage], *, model: str | None = None,
                 job_id: str | None = None) -> BackendReply:
        """The next canned reply; ``calls`` keeps what was sent. ``RuntimeError`` when none is left."""
        self.calls.append(list(messages))
        if self._index >= len(self.replies):
            raise RuntimeError("ScriptedBackend: no more canned replies")
        reply = self.replies[self._index]
        self._index += 1
        return BackendReply(content=reply)

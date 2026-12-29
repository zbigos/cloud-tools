"""What the tunnel logs about a request: its latest message, then token counts and speed."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from .usage import TokenUsage

MAX_MESSAGE_LOG = 200
MAX_TOOL_RESULT = 100  # short, so a prompt sent along with tool results still shows in the log line


def _tool_result_text(part: dict[str, Any]) -> str:
    """One-line summary of an Anthropic ``tool_result`` part. Most turns of a
    coding agent consist of nothing else."""
    text = " ".join((_content_text(part.get("content")) or "(no text)").split())
    if len(text) > MAX_TOOL_RESULT:
        text = text[: MAX_TOOL_RESULT - 1] + "…"
    return f"[tool_result{' error' if part.get('is_error') else ''}] {text}"


def _content_text(content: object) -> str | None:
    """Text of one message ``content``: a plain string, or list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text") \
                    and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, dict) and part.get("type") == "tool_result":
                parts.append(_tool_result_text(part))
        return "\n".join(parts) if parts else None
    return None


def _last_of(items: object) -> str | None:
    """Text of the last item of a messages/input list, whatever its shape."""
    if not isinstance(items, list) or not items:
        return None
    last = items[-1]
    if isinstance(last, str):
        return last
    if not isinstance(last, dict):
        return None
    if "content" in last:
        return _content_text(last["content"])
    # Responses-API items can carry the text directly.
    return last.get("text") if isinstance(last.get("text"), str) else None


def latest_message(body: object) -> str | None:
    """The latest message in a generation request body, or None.

    Handles ``messages`` (chat completions / Anthropic), ``input``
    (Responses API, string or list) and ``prompt`` (legacy completions).
    """
    if not isinstance(body, dict):
        return None
    if msg := _last_of(body.get("messages")):
        return msg
    if isinstance(body.get("input"), str):
        return body["input"]
    if msg := _last_of(body.get("input")):
        return msg
    if isinstance(body.get("prompt"), str):
        return body["prompt"]
    if msg := _last_of(body.get("prompt")):
        return msg
    return None


def _truncate(text: str, limit: int = MAX_MESSAGE_LOG) -> str:
    """``text`` on one line, cut to ``limit`` characters."""
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"


def is_chat_path(path: str) -> bool:
    """OpenAI chat completions, under any prefix."""
    return urlsplit(path).path.rstrip("/").endswith("/chat/completions")


def is_generation_path(path: str) -> bool:
    """Any generation endpoint the proxy knows how to read: OpenAI chat and
    legacy completions, Anthropic messages, and the Responses API."""
    p = urlsplit(path).path.rstrip("/")
    return p.endswith(("/chat/completions", "/completions", "/messages", "/responses"))


def should_log(method: str, path: str) -> bool:
    """Log every POST (whatever endpoint the client picks) and generation
    paths regardless of method; plain GETs like /v1/models stay silent."""
    return method.upper() in {"POST", "PUT", "PATCH"} or is_generation_path(path)


def format_request_log(method: str, path: str, body: object, job_id: str | None = None) -> str:
    """The ``->`` line, written when a request arrives."""
    line = f"-> {method} {urlsplit(path).path}"
    if job_id:
        line += f"  job={job_id}"
    if (msg := latest_message(body)) is not None:
        line += f"  latest message: {_truncate(msg)!r}"
    return line


def format_completion_log(method: str, path: str, usage: TokenUsage | None, elapsed_s: float,
                          job_id: str | None = None) -> str:
    """The ``<-`` line, written when the answer is complete. tok/s counts reasoning tokens too."""
    line = f"<- {method} {urlsplit(path).path}  done in {elapsed_s:.2f}s"
    if job_id:
        line += f"  job={job_id}"
    if usage is None:
        return f"{line}: usage unavailable"
    parts = [f"reasoning={usage.reasoning_tokens if usage.reasoning_tokens is not None else '?'}",
             f"output={usage.output_tokens if usage.output_tokens is not None else '?'}"]
    if usage.prompt_tokens is not None:
        parts.append(f"prompt={usage.prompt_tokens}")
    if usage.total_tokens is not None:
        parts.append(f"total={usage.total_tokens}")
    line += ": " + " ".join(parts)
    if usage.completion_tokens is not None and elapsed_s > 0:
        line += f"  {usage.completion_tokens / elapsed_s:.1f} tok/s"
    return line

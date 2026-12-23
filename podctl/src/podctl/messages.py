"""The latest message of a generation request, for the tunnel's request log."""

from __future__ import annotations

MAX_TOOL_RESULT = 100  # short, so a prompt sent along with tool results still shows in the log line


def _tool_result_text(part: dict) -> str:
    """One-line summary of an Anthropic ``tool_result`` part. Most turns of a
    coding agent consist of nothing else."""
    text = " ".join((_content_text(part.get("content")) or "(no text)").split())
    if len(text) > MAX_TOOL_RESULT:
        text = text[: MAX_TOOL_RESULT - 1] + "…"
    return f"[tool_result{' error' if part.get('is_error') else ''}] {text}"


def _content_text(content) -> str | None:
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


def _last_of(items) -> str | None:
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


def latest_message(body) -> str | None:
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

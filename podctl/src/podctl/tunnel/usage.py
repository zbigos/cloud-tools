"""Token counts from model API responses, whatever the API flavour.

OpenAI chat/completions report ``prompt_tokens``/``completion_tokens``, the
Responses API ``input_tokens``/``output_tokens``. Anthropic ``/v1/messages``
uses the same names but leaves cached input out of ``input_tokens`` and, when
streaming, spreads the counts over ``message_start`` and ``message_delta``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


def _as_int(value: object) -> int | None:
    """``value`` if it is an int (bool does not count), else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@dataclass(frozen=True)
class TokenUsage:
    """Token counts of one response; None for what the API did not report.

    ``completion_tokens`` includes reasoning, ``prompt_tokens`` includes cached input.
    """

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None

    @property
    def output_tokens(self) -> int | None:
        """Generated tokens that aren't reasoning (completion minus reasoning)."""
        if self.completion_tokens is None:
            return None
        if self.reasoning_tokens is None:
            return self.completion_tokens
        return max(0, self.completion_tokens - self.reasoning_tokens)


def _first_int(mapping: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    """The first of ``keys`` that holds an int."""
    for key in keys:
        if (value := _as_int(mapping.get(key))) is not None:
            return value
    return None


def _prompt_tokens(u: dict[str, Any]) -> int | None:
    """All prompt tokens, cached ones included. OpenAI's counts already include
    them; Anthropic reports them next to ``input_tokens``."""
    if (prompt := _as_int(u.get("prompt_tokens"))) is not None:
        return prompt
    counts = [_as_int(u.get(k)) for k in
              ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")]
    known = [c for c in counts if c is not None]
    return sum(known) if known else None


def usage_from_block(u: object) -> TokenUsage | None:
    """``TokenUsage`` from a bare ``usage`` object, any API flavour."""
    if not isinstance(u, dict):
        return None
    details = u.get("completion_tokens_details") or u.get("output_tokens_details")
    reasoning = _as_int(details.get("reasoning_tokens")) if isinstance(details, dict) else None
    if reasoning is None:
        reasoning = _as_int(u.get("reasoning_tokens"))
    prompt = _prompt_tokens(u)
    completion = _first_int(u, ("completion_tokens", "output_tokens"))
    total = _as_int(u.get("total_tokens"))
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    if prompt is None and completion is None and total is None and reasoning is None:
        return None  # an empty usage object: nothing learned yet
    return TokenUsage(prompt, completion, total, reasoning)


def usage_from_payload(payload: object) -> TokenUsage | None:
    """``TokenUsage`` from a (non-streaming) response body.

    Top-level ``usage`` (chat/completions, Anthropic messages) or nested
    under ``response.usage`` (Responses API).
    """
    if not isinstance(payload, dict):
        return None
    if (usage := usage_from_block(payload.get("usage"))) is not None:
        return usage
    response = payload.get("response")
    if isinstance(response, dict):
        return usage_from_block(response.get("usage"))
    return None


def _latest(base: int | None, extra: int | None) -> int | None:
    """``extra`` unless it is None."""
    return base if extra is None else extra


def merge_usage(base: TokenUsage | None, extra: TokenUsage | None) -> TokenUsage | None:
    """Overlay ``extra``'s reported fields onto ``base`` (for streamed APIs
    that report prompt and output counts in separate events)."""
    if extra is None or base is None:
        return base or extra
    completion = _latest(base.completion_tokens, extra.completion_tokens)
    # A later event may repeat input_tokens without the cache counts: keep the larger number.
    prompt = max((p for p in (base.prompt_tokens, extra.prompt_tokens) if p is not None), default=None)
    if prompt is None or completion is None:
        total = _latest(base.total_tokens, extra.total_tokens)
    elif extra.total_tokens is not None and (extra.prompt_tokens, extra.completion_tokens) == (prompt, completion):
        total = extra.total_tokens
    else:  # never keep message_start's total: it counts only the first output token(s)
        total = prompt + completion
    return TokenUsage(prompt, completion, total, _latest(base.reasoning_tokens, extra.reasoning_tokens))


def usage_from_event(payload: object) -> TokenUsage | None:
    """``TokenUsage`` from one streaming event, merged by the caller.

    Handles a chunk with a top-level ``usage``, a Responses-API
    ``response.completed`` (``response.usage``), and Anthropic's split
    ``message_start`` (input count) / ``message_delta`` (output count).
    """
    if not isinstance(payload, dict):
        return None
    if (usage := usage_from_payload(payload)) is not None:
        return usage
    message = payload.get("message")
    if isinstance(message, dict):
        return usage_from_block(message.get("usage"))
    delta = payload.get("delta")
    if isinstance(delta, dict):
        return usage_from_block(delta.get("usage"))
    return None


def usage_from_sse_data(data: str) -> TokenUsage | None:
    """``TokenUsage`` from one SSE ``data:`` payload (streaming chunk)."""
    try:
        return usage_from_event(json.loads(data))
    except (ValueError, TypeError):
        return None

"""Token counts and log lines for what Claude Code sends and gets back."""

import json
from typing import Any

from podctl.tunnel import request_log
from podctl.tunnel.usage import TokenUsage, merge_usage, usage_from_event, usage_from_payload


def merged(*events: dict[str, Any]) -> TokenUsage | None:
    total: TokenUsage | None = None
    for event in events:
        total = merge_usage(total, usage_from_event(event))
    return total


def start(**usage: int) -> dict[str, Any]:
    return {"type": "message_start", "message": {"usage": usage}}


def delta(**usage: int) -> dict[str, Any]:
    return {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": usage}


def test_stream_total_is_not_the_partial_one_from_message_start() -> None:
    got = merged(start(input_tokens=10, output_tokens=1), delta(output_tokens=42))
    assert got == TokenUsage(10, 42, 52, None)


def test_cached_input_counts_as_prompt() -> None:
    usage = {"input_tokens": 5, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 95, "output_tokens": 7}
    assert usage_from_payload({"usage": usage}) == TokenUsage(1000, 7, 1007, None)
    assert usage_from_payload({"usage": {"cache_read_input_tokens": None, "input_tokens": 5}}) == TokenUsage(5)


def test_delta_repeating_input_tokens_does_not_drop_the_cached_ones() -> None:
    got = merged(start(input_tokens=5, cache_read_input_tokens=900, output_tokens=0),
                 delta(input_tokens=5, output_tokens=42))
    assert got == TokenUsage(905, 42, 947, None)


def test_openai_cached_tokens_are_not_counted_twice() -> None:
    usage = {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105,
             "prompt_tokens_details": {"cached_tokens": 90}}
    assert usage_from_payload({"usage": usage}) == TokenUsage(100, 5, 105, None)


def tool_result(content: object, **extra: object) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": "t1", "content": content, **extra}


def latest(*parts: dict[str, Any]) -> str | None:
    return request_log.latest_message({"messages": [{"role": "user", "content": list(parts)}]})


def test_tool_results_are_summarised() -> None:
    assert latest(tool_result("3 passed\nin 0.1s")) == "[tool_result] 3 passed in 0.1s"
    assert latest(tool_result([{"type": "text", "text": "ok"}])) == "[tool_result] ok"
    assert latest(tool_result("boom", is_error=True)) == "[tool_result error] boom"
    assert latest(tool_result([{"type": "image", "source": {}}])) == "[tool_result] (no text)"
    assert latest(tool_result(None)) == "[tool_result] (no text)"


def test_long_tool_result_leaves_room_for_the_prompt_after_it() -> None:
    body = {"messages": [{"role": "user", "content": [
        tool_result("x" * 5000), {"type": "text", "text": "now fix the tests"}]}]}
    line = request_log.format_request_log("POST", "/v1/messages", json.loads(json.dumps(body)))
    assert "[tool_result] xxx" in line and "now fix the tests" in line

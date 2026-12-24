"""What the tunnel's proxy reads from requests and responses, and the log lines it makes of it."""

import json

from podctl.tunnel.request_body import prepare_forward_body
from podctl.tunnel.request_log import format_completion_log, format_request_log, latest_message, should_log
from podctl.tunnel.usage import TokenUsage, merge_usage, usage_from_event, usage_from_payload


def test_latest_message_string_and_parts() -> None:
    assert latest_message({"messages": [{"role": "user", "content": "first"},
                                               {"role": "user", "content": "hello there"}]}) == "hello there"
    parts = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "look at "}, {"type": "image_url", "image_url": {}},
        {"type": "text", "text": "this"}]}]}
    assert latest_message(parts) == "look at \nthis"
    assert latest_message({"messages": []}) is None
    assert latest_message({"messages": [{"role": "user"}]}) is None
    # Anthropic blocks, Responses input, legacy prompt
    assert latest_message({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "anthropic hi"}]}]}) == "anthropic hi"
    assert latest_message({"input": "plain responses prompt"}) == "plain responses prompt"
    assert latest_message({"input": [{"role": "user", "content": [
        {"type": "input_text", "text": "responses latest"}]}]}) == "responses latest"
    assert latest_message({"prompt": "legacy prompt"}) == "legacy prompt"


def test_usage_from_payload() -> None:
    u = usage_from_payload({"usage": {
        "prompt_tokens": 128, "completion_tokens": 1154, "total_tokens": 1282,
        "completion_tokens_details": {"reasoning_tokens": 842}}})
    assert u == TokenUsage(128, 1154, 1282, 842)
    assert u.output_tokens == 312
    # no reasoning detail: output is the whole completion
    plain = usage_from_payload({"usage": {"prompt_tokens": 1, "completion_tokens": 5}})
    assert plain and plain.output_tokens == 5
    assert usage_from_payload({"choices": []}) is None
    # Anthropic: input/output, total computed, no separate reasoning count
    anthropic = usage_from_payload({"usage": {"input_tokens": 20, "output_tokens": 13}})
    assert anthropic == TokenUsage(20, 13, 33, None) and anthropic.output_tokens == 13
    # Responses API: output_tokens_details + nested response.usage
    responses = usage_from_payload({"response": {"usage": {
        "input_tokens": 30, "output_tokens": 21, "output_tokens_details": {"reasoning_tokens": 8}}}})
    assert responses == TokenUsage(30, 21, 51, 8) and responses.output_tokens == 13


def test_usage_from_event_merges_anthropic_split_events() -> None:
    start = usage_from_event({"type": "message_start", "message": {"usage": {"input_tokens": 20}}})
    delta = usage_from_event({"type": "message_delta", "delta": {"usage": {"output_tokens": 13}}})
    merged = merge_usage(start, delta)
    assert merged == TokenUsage(20, 13, 33, None)
    assert usage_from_event({"type": "content_block_delta"}) is None


def test_log_lines_include_job_id_when_present() -> None:
    req = format_request_log("POST", "/v1/chat/completions", {"messages": []},
                                    job_id="abc123")
    assert "job=abc123" in req
    done = format_completion_log(
        "POST", "/v1/chat/completions",
        TokenUsage(prompt_tokens=98765, completion_tokens=42,
                          total_tokens=98807), 1.5, job_id="abc123")
    assert "job=abc123" in done and "prompt=98765" in done


def test_log_lines() -> None:
    body = {"messages": [{"role": "user", "content": "hi\nthere"}]}
    assert "latest message: 'hi there'" in format_request_log("POST", "/v1/chat/completions", body)
    line = format_completion_log("POST", "/v1/chat/completions",
                                        TokenUsage(128, 1154, 1282, 842), elapsed_s=11.54)
    assert "done in 11.54s" in line and "reasoning=842" in line and "output=312" in line
    assert "prompt=128" in line and "total=1282" in line and "100.0 tok/s" in line
    assert "usage unavailable" in format_completion_log("POST", "/v1/chat/completions", None, 1.0)


def test_prepare_forward_body_injects_include_usage_only_for_streaming() -> None:
    raw = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
    forward, is_stream = prepare_forward_body(raw, "/v1/chat/completions")
    assert is_stream and json.loads(forward)["stream_options"] == {"include_usage": True}
    raw2 = json.dumps({"model": "m", "stream": True, "stream_options": {"include_usage": False}}).encode()
    assert json.loads(prepare_forward_body(raw2, "/v1/chat/completions")[0])["stream_options"] == {"include_usage": True}
    raw_true = json.dumps({"model": "m", "stream": True, "stream_options": {"include_usage": True}}).encode()
    assert prepare_forward_body(raw_true, "/v1/chat/completions")[0] == raw_true  # already set: untouched
    raw3 = json.dumps({"model": "m", "stream": False, "messages": []}).encode()
    assert prepare_forward_body(raw3, "/v1/chat/completions") == (raw3, False)
    assert prepare_forward_body(b"not json", "/v1/chat/completions") == (b"not json", False)
    # Anthropic / Responses streams: flagged as streaming, body untouched
    for path in ("/v1/messages", "/v1/responses"):
        raw = json.dumps({"stream": True}).encode()
        assert prepare_forward_body(raw, path) == (raw, True)
    assert should_log("POST", "/anything") and not should_log("GET", "/v1/models")
    assert should_log("GET", "/v1/completions")

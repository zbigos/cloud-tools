"""Tunnel logging proxy: message/usage extraction, log lines, and an
end-to-end proxy against a fake upstream (no ssh needed)."""

import http.client
import http.server
import json
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from podctl.tunnel import request_log, usage
from podctl.tunnel import proxy as tunnel

Proxy = tuple[int, list[str]]  # port, log lines


# ------------------------------------------------------------ extraction --
def test_latest_message_string_and_parts() -> None:
    assert request_log.latest_message({"messages": [{"role": "user", "content": "first"},
                                               {"role": "user", "content": "hello there"}]}) == "hello there"
    parts = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "look at "}, {"type": "image_url", "image_url": {}},
        {"type": "text", "text": "this"}]}]}
    assert request_log.latest_message(parts) == "look at \nthis"
    assert request_log.latest_message({"messages": []}) is None
    assert request_log.latest_message({"messages": [{"role": "user"}]}) is None
    # Anthropic blocks, Responses input, legacy prompt
    assert request_log.latest_message({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "anthropic hi"}]}]}) == "anthropic hi"
    assert request_log.latest_message({"input": "plain responses prompt"}) == "plain responses prompt"
    assert request_log.latest_message({"input": [{"role": "user", "content": [
        {"type": "input_text", "text": "responses latest"}]}]}) == "responses latest"
    assert request_log.latest_message({"prompt": "legacy prompt"}) == "legacy prompt"


def test_usage_from_payload() -> None:
    u = usage.usage_from_payload({"usage": {
        "prompt_tokens": 128, "completion_tokens": 1154, "total_tokens": 1282,
        "completion_tokens_details": {"reasoning_tokens": 842}}})
    assert u == usage.TokenUsage(128, 1154, 1282, 842)
    assert u.output_tokens == 312
    # no reasoning detail: output is the whole completion
    assert usage.usage_from_payload({"usage": {"prompt_tokens": 1, "completion_tokens": 5}}).output_tokens == 5
    assert usage.usage_from_payload({"choices": []}) is None
    # Anthropic: input/output, total computed, no separate reasoning count
    anthropic = usage.usage_from_payload({"usage": {"input_tokens": 20, "output_tokens": 13}})
    assert anthropic == usage.TokenUsage(20, 13, 33, None) and anthropic.output_tokens == 13
    # Responses API: output_tokens_details + nested response.usage
    responses = usage.usage_from_payload({"response": {"usage": {
        "input_tokens": 30, "output_tokens": 21, "output_tokens_details": {"reasoning_tokens": 8}}}})
    assert responses == usage.TokenUsage(30, 21, 51, 8) and responses.output_tokens == 13


def test_usage_from_event_merges_anthropic_split_events() -> None:
    start = usage.usage_from_event({"type": "message_start", "message": {"usage": {"input_tokens": 20}}})
    delta = usage.usage_from_event({"type": "message_delta", "delta": {"usage": {"output_tokens": 13}}})
    merged = usage.merge_usage(start, delta)
    assert merged == usage.TokenUsage(20, 13, 33, None)
    assert usage.usage_from_event({"type": "content_block_delta"}) is None


def test_log_lines_include_job_id_when_present() -> None:
    req = request_log.format_request_log("POST", "/v1/chat/completions", {"messages": []},
                                    job_id="abc123")
    assert "job=abc123" in req
    done = request_log.format_completion_log(
        "POST", "/v1/chat/completions",
        usage.TokenUsage(prompt_tokens=98765, completion_tokens=42,
                          total_tokens=98807), 1.5, job_id="abc123")
    assert "job=abc123" in done and "prompt=98765" in done


def test_log_lines() -> None:
    body = {"messages": [{"role": "user", "content": "hi\nthere"}]}
    assert "latest message: 'hi there'" in request_log.format_request_log("POST", "/v1/chat/completions", body)
    line = request_log.format_completion_log("POST", "/v1/chat/completions",
                                        usage.TokenUsage(128, 1154, 1282, 842), elapsed_s=11.54)
    assert "done in 11.54s" in line and "reasoning=842" in line and "output=312" in line
    assert "prompt=128" in line and "total=1282" in line and "100.0 tok/s" in line
    assert "usage unavailable" in request_log.format_completion_log("POST", "/v1/chat/completions", None, 1.0)


def test_prepare_forward_body_injects_include_usage_only_for_streaming() -> None:
    raw = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
    forward, is_stream = tunnel.prepare_forward_body(raw, "/v1/chat/completions")
    assert is_stream and json.loads(forward)["stream_options"] == {"include_usage": True}
    raw2 = json.dumps({"model": "m", "stream": True, "stream_options": {"include_usage": False}}).encode()
    assert json.loads(tunnel.prepare_forward_body(raw2, "/v1/chat/completions")[0])["stream_options"] == {"include_usage": True}
    raw_true = json.dumps({"model": "m", "stream": True, "stream_options": {"include_usage": True}}).encode()
    assert tunnel.prepare_forward_body(raw_true, "/v1/chat/completions")[0] == raw_true  # already set: untouched
    raw3 = json.dumps({"model": "m", "stream": False, "messages": []}).encode()
    assert tunnel.prepare_forward_body(raw3, "/v1/chat/completions") == (raw3, False)
    assert tunnel.prepare_forward_body(b"not json", "/v1/chat/completions") == (b"not json", False)
    # Anthropic / Responses streams: flagged as streaming, body untouched
    for path in ("/v1/messages", "/v1/responses"):
        raw = json.dumps({"stream": True}).encode()
        assert tunnel.prepare_forward_body(raw, path) == (raw, True)
    assert request_log.should_log("POST", "/anything") and not request_log.should_log("GET", "/v1/models")
    assert request_log.should_log("GET", "/v1/completions")


# ------------------------------------------------------------- integration --
class FakeUpstream(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    received: list[tuple[str, dict[str, Any]]] = []  # (path, body dict) for assertions

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        payload = json.dumps({"object": "list", "data": [{"id": "fake-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_sse(self, events: list[dict[str, Any]]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for event in events:
            frame = f"data: {json.dumps(event)}\n\n".encode()
            self.wfile.write(f"{len(frame):x}\r\n".encode() + frame + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).received.append((self.path, body))
        if self.path == "/v1/messages":
            if body.get("drop"):
                # One usage event, then the connection dies mid-stream
                # (no terminal chunk), as when the tunnel is torn down.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                frame = f"data: {json.dumps({'type': 'message_start', 'message': {'usage': {'input_tokens': 20}}})}\n\n".encode()
                self.wfile.write(f"{len(frame):x}\r\n".encode() + frame + b"\r\n")
                self.wfile.flush()
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_WR)
                return
            if body.get("stream"):
                self._send_sse([
                    {"type": "message_start", "message": {"usage": {"input_tokens": 20}}},
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}},
                    {"type": "message_delta", "delta": {"usage": {"output_tokens": 13}}},
                ])
            else:
                self._send_json({"content": [{"type": "text", "text": "hi"}],
                                 "usage": {"input_tokens": 20, "output_tokens": 13}})
            return
        if self.path == "/v1/responses":
            if body.get("stream"):
                self._send_sse([{"type": "response.completed", "response": {"usage": {
                    "input_tokens": 30, "output_tokens": 21,
                    "output_tokens_details": {"reasoning_tokens": 8}}}}])
            else:
                self._send_json({"output": [], "usage": {
                    "input_tokens": 30, "output_tokens": 21,
                    "output_tokens_details": {"reasoning_tokens": 8}}})
            return
        if body.get("slow"):
            # One tiny chunk, a long pause, then the rest: the proxy must
            # forward the first chunk promptly, not wait for 8192 bytes.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            frame = f"data: {json.dumps({'choices': [{'delta': {'content': 'first'}}]})}\n\n".encode()
            self.wfile.write(f"{len(frame):x}\r\n".encode() + frame + b"\r\n")
            self.wfile.flush()
            time.sleep(0.6)
            frame = f"data: {json.dumps({'choices': [{'delta': {'content': 'second'}}]})}\n\n".encode()
            self.wfile.write(f"{len(frame):x}\r\n".encode() + frame + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            return
        if body.get("stream"):
            chunks = [
                {"choices": [{"delta": {"content": "hel"}}], "usage": None},
                {"choices": [{"delta": {"content": "lo"}}], "usage": None},
                {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 10, "completion_tokens": 7,
                                                        "total_tokens": 17,
                                                        "completion_tokens_details": {"reasoning_tokens": 4}}},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for c in chunks:
                frame = f"data: {json.dumps(c)}\n\n".encode()
                self.wfile.write(f"{len(frame):x}\r\n".encode() + frame + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
        else:
            payload = json.dumps({"choices": [{"message": {"content": "hello"}}],
                                  "usage": {"prompt_tokens": 10, "completion_tokens": 9, "total_tokens": 19,
                                            "completion_tokens_details": {"reasoning_tokens": 5}}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)


@pytest.fixture
def proxy() -> Iterator[Proxy]:
    FakeUpstream.received = []
    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", tunnel.free_port()), FakeUpstream)
    upstream.daemon_threads = True
    threading.Thread(target=upstream.serve_forever, args=(0.01,), daemon=True).start()
    lines: list[str] = []
    srv = tunnel.TunnelProxy(tunnel.free_port(), upstream.server_address[1], say=lines.append)
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    yield srv.server_address[1], lines
    srv.shutdown(); srv.server_close()
    upstream.shutdown(); upstream.server_close()


def post(port: int, payload: dict[str, Any], path: str = "/v1/chat/completions") -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", path, body=json.dumps(payload),
                 headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, r.read().decode()


def _completion_line(lines: list[str], timeout: float = 5.0) -> str | None:
    """The proxy logs completion after relaying, so wait for it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        done = [ln for ln in lines if ln.startswith("<-")]
        if done:
            return done[0]
        time.sleep(0.02)
    return None


def test_proxy_logs_non_streaming_request_and_usage(proxy: Proxy) -> None:
    port, lines = proxy
    status, body = post(port, {"model": "fake-model", "messages": [
        {"role": "user", "content": "first"}, {"role": "user", "content": "the latest one"}]})
    assert status == 200 and json.loads(body)["choices"][0]["message"]["content"] == "hello"
    assert any("latest message: 'the latest one'" in ln for ln in lines), lines
    done = _completion_line(lines)
    assert done and "reasoning=5" in done and "output=4" in done and "tok/s" in done, lines
    # non-streaming request forwarded unchanged
    assert FakeUpstream.received[0][1].get("stream_options") is None


def test_proxy_streams_and_logs_usage(proxy: Proxy) -> None:
    port, lines = proxy
    status, body = post(port, {"model": "fake-model", "stream": True,
                               "messages": [{"role": "user", "content": "stream please"}]})
    assert status == 200 and "hel" in body and "lo" in body
    # proxy asked upstream for a usage chunk, upstream saw it
    assert FakeUpstream.received[0][1]["stream_options"] == {"include_usage": True}
    done = _completion_line(lines)
    assert done and "reasoning=4" in done and "output=3" in done and "tok/s" in done, lines


def test_proxy_logs_anthropic_messages(proxy: Proxy) -> None:
    port, lines = proxy
    status, body = post(port, {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "anthropic latest"}]}]}, path="/v1/messages")
    assert status == 200 and "hi" in body
    assert any("latest message: 'anthropic latest'" in ln for ln in lines), lines
    done = _completion_line(lines)
    assert done and "/v1/messages" in done and "prompt=20" in done and "output=13" in done and "tok/s" in done, lines


def test_proxy_logs_anthropic_streaming_split_usage(proxy: Proxy) -> None:
    port, lines = proxy
    status, body = post(port, {"model": "m", "stream": True, "messages": []}, path="/v1/messages")
    assert status == 200 and "message_delta" in body
    done = _completion_line(lines)
    assert done and "prompt=20" in done and "output=13" in done and "total=33" in done, lines


def test_proxy_logs_responses_api(proxy: Proxy) -> None:
    port, lines = proxy
    status, _ = post(port, {"model": "m", "input": "responses latest"}, path="/v1/responses")
    assert status == 200
    assert any("latest message: 'responses latest'" in ln for ln in lines), lines
    done = _completion_line(lines)
    assert done and "/v1/responses" in done and "reasoning=8" in done and "output=13" in done, lines


def test_proxy_passes_other_endpoints_through_unlogged(proxy: Proxy) -> None:
    port, lines = proxy
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/v1/models")
    assert conn.getresponse().status == 200
    assert lines == []


def test_proxy_forwards_stream_chunks_as_they_arrive(proxy: Proxy) -> None:
    """A slow upstream must not hold back early chunks: first byte should
    reach the client well before the upstream's pause ends."""
    port, _lines = proxy
    payload = json.dumps({"model": "fake-model", "stream": True, "slow": True,
                          "messages": [{"role": "user", "content": "slow please"}]}).encode()
    head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
            f"Connection: close\r\n\r\n").encode()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(head + payload)
        started = time.monotonic()
        buf = b""
        while b"first" not in buf:
            chunk = sock.recv(4096)
            assert chunk, "connection closed before first chunk arrived"
            buf += chunk
        first_arrived = time.monotonic() - started
        rest = b""
        while chunk := sock.recv(4096):
            rest += chunk
    assert b"second" in rest
    assert first_arrived < 0.45, f"first chunk took {first_arrived:.2f}s (upstream pauses 0.6s)"


def test_proxy_ends_truncated_stream_cleanly(proxy: Proxy) -> None:
    """Upstream dropping mid-stream: forward what arrived, terminate the
    chunked response, and log a completion line instead of 'failed'."""
    port, lines = proxy
    status, body = post(port, {"model": "m", "stream": True, "drop": True}, path="/v1/messages")
    assert status == 200 and "message_start" in body
    done = _completion_line(lines)
    assert done and "prompt=20" in done, lines
    assert not any("failed" in ln for ln in lines), lines


def test_proxy_forwards_chunked_request_bodies(proxy: Proxy) -> None:
    """Clients that send Transfer-Encoding: chunked must not arrive empty."""
    port, lines = proxy
    payload = json.dumps({"model": "fake-model",
                          "messages": [{"role": "user", "content": "chunked hello"}]}).encode()
    head = ("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n").encode()
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(head + f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n")
        response = b""
        while chunk := sock.recv(4096):
            response += chunk
    assert b'"content": "hello"' in response
    assert FakeUpstream.received[0][1]["messages"][0]["content"] == "chunked hello"
    assert any("latest message: 'chunked hello'" in ln for ln in lines), lines

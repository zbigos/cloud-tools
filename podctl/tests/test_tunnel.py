"""Tunnel logging proxy: message/usage extraction, log lines, and an
end-to-end proxy against a fake upstream (no ssh needed)."""

import http.client
import http.server
import json
import threading
import time

import pytest

from podctl import tunnel


# ------------------------------------------------------------ extraction --
def test_latest_message_string_and_parts():
    assert tunnel.latest_message({"messages": [{"role": "user", "content": "first"},
                                               {"role": "user", "content": "hello there"}]}) == "hello there"
    parts = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "look at "}, {"type": "image_url", "image_url": {}},
        {"type": "text", "text": "this"}]}]}
    assert tunnel.latest_message(parts) == "look at \nthis"
    assert tunnel.latest_message({"messages": []}) is None
    assert tunnel.latest_message({"prompt": "no messages"}) is None
    assert tunnel.latest_message({"messages": [{"role": "user"}]}) is None


def test_usage_from_payload():
    u = tunnel.usage_from_payload({"usage": {
        "prompt_tokens": 128, "completion_tokens": 1154, "total_tokens": 1282,
        "completion_tokens_details": {"reasoning_tokens": 842}}})
    assert u == tunnel.TokenUsage(128, 1154, 1282, 842)
    assert u.output_tokens == 312
    # no reasoning detail: output is the whole completion
    assert tunnel.usage_from_payload({"usage": {"prompt_tokens": 1, "completion_tokens": 5}}).output_tokens == 5
    assert tunnel.usage_from_payload({"choices": []}) is None


def test_log_lines():
    body = {"messages": [{"role": "user", "content": "hi\nthere"}]}
    assert "latest message: 'hi there'" in tunnel.format_request_log("POST", "/v1/chat/completions", body)
    line = tunnel.format_completion_log("POST", "/v1/chat/completions",
                                        tunnel.TokenUsage(128, 1154, 1282, 842), elapsed_s=11.54)
    assert "done in 11.54s" in line and "reasoning=842" in line and "output=312" in line
    assert "prompt=128" in line and "total=1282" in line and "100.0 tok/s" in line
    assert "usage unavailable" in tunnel.format_completion_log("POST", "/v1/chat/completions", None, 1.0)


def test_prepare_forward_body_injects_include_usage_only_for_streaming():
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


# ------------------------------------------------------------- integration --
class FakeUpstream(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    received = []  # (path, body dict) for assertions

    def log_message(self, *args):
        pass

    def do_GET(self):
        payload = json.dumps({"object": "list", "data": [{"id": "fake-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).received.append((self.path, body))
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
def proxy():
    FakeUpstream.received = []
    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", tunnel.free_port()), FakeUpstream)
    upstream.daemon_threads = True
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    lines = []
    srv = tunnel.TunnelProxy(tunnel.free_port(), upstream.server_address[1], say=lines.append)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], lines
    srv.shutdown(); srv.server_close()
    upstream.shutdown(); upstream.server_close()


def post(port, payload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(payload),
                 headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, r.read().decode()


def _completion_line(lines, timeout=5.0):
    """The proxy logs completion after relaying, so wait for it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        done = [ln for ln in lines if ln.startswith("<-")]
        if done:
            return done[0]
        time.sleep(0.02)
    return None


def test_proxy_logs_non_streaming_request_and_usage(proxy):
    port, lines = proxy
    status, body = post(port, {"model": "fake-model", "messages": [
        {"role": "user", "content": "first"}, {"role": "user", "content": "the latest one"}]})
    assert status == 200 and json.loads(body)["choices"][0]["message"]["content"] == "hello"
    assert any("latest message: 'the latest one'" in ln for ln in lines), lines
    done = _completion_line(lines)
    assert done and "reasoning=5" in done and "output=4" in done and "tok/s" in done, lines
    # non-streaming request forwarded unchanged
    assert FakeUpstream.received[0][1].get("stream_options") is None


def test_proxy_streams_and_logs_usage(proxy):
    port, lines = proxy
    status, body = post(port, {"model": "fake-model", "stream": True,
                               "messages": [{"role": "user", "content": "stream please"}]})
    assert status == 200 and "hel" in body and "lo" in body
    # proxy asked upstream for a usage chunk, upstream saw it
    assert FakeUpstream.received[0][1]["stream_options"] == {"include_usage": True}
    done = _completion_line(lines)
    assert done and "reasoning=4" in done and "output=3" in done and "tok/s" in done, lines


def test_proxy_passes_other_endpoints_through_unlogged(proxy):
    port, lines = proxy
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/v1/models")
    assert conn.getresponse().status == 200
    assert lines == []

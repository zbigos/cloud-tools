"""The tunnel's logging proxy end to end, against a fake upstream (no ssh needed)."""

import http.client
import http.server
import json
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
from fake_upstream import FakeUpstream

from podctl.tunnel.ports import free_port
from podctl.tunnel.proxy import TunnelProxy

Proxy = tuple[int, list[str]]  # port, log lines


@pytest.fixture
def proxy() -> Iterator[Proxy]:
    FakeUpstream.received = []
    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", free_port()), FakeUpstream)
    upstream.daemon_threads = True
    threading.Thread(target=upstream.serve_forever, args=(0.01,), daemon=True).start()
    lines: list[str] = []
    srv = TunnelProxy(free_port(), upstream.server_address[1], say=lines.append)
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

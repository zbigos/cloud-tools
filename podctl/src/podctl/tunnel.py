"""Logging HTTP proxy in front of the ``podctl model tunnel`` SSH forward.

A bare ``ssh -L`` forward is opaque: nothing on this side sees the requests
or the token counts. So the tunnel instead runs ``ssh -L`` to a throwaway
local port and this proxy in front of it, on the port the user asked for:

    client -> TunnelProxy (this module) -> ssh -L backend -> pod :8000

For chat completions the proxy logs, to stderr:

  * on receipt, the latest (last) message in ``messages``;
  * once the response is complete, the reasoning / output / prompt / total
    token counts from the response ``usage`` block and the generation
    rate (``completion_tokens`` / elapsed seconds, so ``tok/s`` includes
    the reasoning tokens -- they are generated too).

Streaming responses are forwarded chunk-by-chunk as they arrive (not
buffered), and the proxy asks the upstream for a trailing ``usage`` chunk
by setting ``stream_options.include_usage`` on requests that didn't
already set it; without that, streamed responses carry no token counts
at all. Everything else passes through untouched, and ``--no-log``
disables both lines.
"""

from __future__ import annotations

import http.client
import http.server
import json
import socket
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

MAX_MESSAGE_LOG = 200

_HOP_BY_HOP = {"host", "connection", "content-length", "transfer-encoding",
               "keep-alive", "te", "trailer", "upgrade"}


# ------------------------------------------------------------- extraction --
def _as_int(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _content_text(content) -> str | None:
    """Text of one message ``content``: a plain string, or list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts) if parts else None
    return None


def latest_message(body) -> str | None:
    """The last message in a chat-completions request body, or None."""
    if not isinstance(body, dict):
        return None
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    last = messages[-1]
    return _content_text(last.get("content")) if isinstance(last, dict) else None


@dataclass(frozen=True)
class TokenUsage:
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


def usage_from_payload(payload) -> TokenUsage | None:
    """``TokenUsage`` from a (non-streaming) OpenAI-style response body."""
    if not isinstance(payload, dict) or not isinstance(payload.get("usage"), dict):
        return None
    u = payload["usage"]
    details = u.get("completion_tokens_details")
    reasoning = _as_int(details.get("reasoning_tokens")) if isinstance(details, dict) else None
    if reasoning is None:
        reasoning = _as_int(u.get("reasoning_tokens"))
    total = _as_int(u.get("total_tokens"))
    prompt, completion = _as_int(u.get("prompt_tokens")), _as_int(u.get("completion_tokens"))
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return TokenUsage(prompt, completion, total, reasoning)


def usage_from_sse_data(data: str) -> TokenUsage | None:
    """``TokenUsage`` from one SSE ``data:`` payload (streaming chunk)."""
    try:
        return usage_from_payload(json.loads(data))
    except (ValueError, TypeError):
        return None


def _truncate(text: str, limit: int = MAX_MESSAGE_LOG) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"


# ---------------------------------------------------------------- logging --
def is_chat_path(path: str) -> bool:
    return urlsplit(path).path.rstrip("/").endswith("/chat/completions")


def is_completion_path(path: str) -> bool:
    p = urlsplit(path).path.rstrip("/")
    return p.endswith("/chat/completions") or p.endswith("/completions")


def format_request_log(method: str, path: str, body) -> str:
    line = f"-> {method} {urlsplit(path).path}"
    if (msg := latest_message(body)) is not None:
        line += f"  latest message: {_truncate(msg)!r}"
    return line


def format_completion_log(method: str, path: str, usage: TokenUsage | None, elapsed_s: float) -> str:
    line = f"<- {method} {urlsplit(path).path}  done in {elapsed_s:.2f}s"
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


def prepare_forward_body(body: bytes, path: str) -> tuple[bytes, bool]:
    """Return ``(body to forward, is_stream)`` for a request.

    Streaming chat requests get ``stream_options.include_usage`` so the
    upstream reports token counts in a final chunk; other requests are
    forwarded byte-for-byte.
    """
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        return body, False
    if not isinstance(parsed, dict) or not is_chat_path(path) or parsed.get("stream") is not True:
        return body, False
    opts = parsed.get("stream_options")
    if not isinstance(opts, dict):
        opts = {}
    if opts.get("include_usage") is True:
        return body, True
    parsed["stream_options"] = {**opts, "include_usage": True}
    return json.dumps(parsed).encode(), True


# ------------------------------------------------------------------ proxy --
class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "podctl-tunnel"

    def log_message(self, *args):  # our own two lines replace this
        pass

    def do_GET(self): self._handle()
    def do_POST(self): self._handle()
    def do_PUT(self): self._handle()
    def do_PATCH(self): self._handle()
    def do_DELETE(self): self._handle()
    def do_HEAD(self): self._handle()
    def do_OPTIONS(self): self._handle()

    def _handle(self) -> None:
        server: TunnelProxy = self.server
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        body = self.rfile.read(length) if length else b""
        chat = is_completion_path(self.path)
        forward, is_stream = prepare_forward_body(body, self.path) if chat else (body, False)
        if server.log_requests and chat:
            try:
                server.say(format_request_log(self.command, self.path,
                                              json.loads(body) if body else None))
            except ValueError:
                server.say(format_request_log(self.command, self.path, None))

        started = time.monotonic()
        headers_sent = False
        usage: TokenUsage | None = None
        conn = http.client.HTTPConnection("127.0.0.1", server.backend_port, timeout=3600)
        try:
            req_headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP}
            if forward:
                req_headers["Content-Length"] = str(len(forward))
            conn.request(self.command, self.path, body=forward or None, headers=req_headers)
            resp = conn.getresponse()
            streaming = is_stream or "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
            if not streaming:
                # Buffer: the response is complete anyway, and this lets us
                # frame it with a Content-Length even if upstream was chunked.
                data = resp.read()
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() not in _HOP_BY_HOP:
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                headers_sent = True
                self.wfile.write(data)
                try:
                    usage = usage_from_payload(json.loads(data))
                except (ValueError, TypeError):
                    usage = None
            else:
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() not in _HOP_BY_HOP:
                        self.send_header(k, v)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                headers_sent = True
                usage = self._relay_stream(resp)
        except (BrokenPipeError, ConnectionResetError):
            return  # client went away; nothing useful left to do
        except Exception as e:  # upstream unreachable / broke mid-response
            if server.log_requests and chat:
                server.say(f"<- {self.command} {urlsplit(self.path).path}  failed after "
                           f"{time.monotonic() - started:.2f}s: {type(e).__name__}: {e}")
            if not headers_sent:
                try:
                    payload = json.dumps({"error": f"podctl tunnel: upstream error: {e}"}).encode()
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return
        finally:
            conn.close()
        if server.log_requests and chat:
            server.say(format_completion_log(self.command, self.path, usage, time.monotonic() - started))

    def _relay_stream(self, resp: http.client.HTTPResponse) -> TokenUsage | None:
        """Forward SSE chunks as they arrive; remember the last usage chunk."""
        usage: TokenUsage | None = None
        buf = b""
        while True:
            chunk = resp.read(8192)
            if not chunk:
                break
            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode("utf-8", "replace").strip()
                if text.startswith("data:") and not text[5:].strip() == "[DONE]":
                    if (u := usage_from_sse_data(text[5:].strip())) is not None:
                        usage = u
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        return usage

class TunnelProxy(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):  # noqa: D102 - stdlib hook
        # Clients routinely close idle HTTP/1.1 keep-alive connections; the
        # resulting reset on the next read is not an error worth printing
        # to the same stderr as the request logs.
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)

    def __init__(self, listen_port: int, backend_port: int, *, host: str = "127.0.0.1",
                 say: Callable[[str], None] | None = None, log_requests: bool = True):
        self.backend_port = backend_port
        self.say = say or (lambda m: print(m, file=sys.stderr))
        self.log_requests = log_requests
        super().__init__((host, listen_port), _Handler)


# ------------------------------------------------------------------ ports --
def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def wait_for_port(port: int, *, timeout: float = 30, proc=None, host: str = "127.0.0.1") -> None:
    """Wait until something accepts connections on ``port`` (the ssh -L)."""
    deadline = time.monotonic() + timeout
    while True:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"ssh tunnel exited (status {proc.returncode}) before forwarding was ready")
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"ssh tunnel not forwarding on {host}:{port} after {timeout:.0f}s") from None
            time.sleep(0.1)

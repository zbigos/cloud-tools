"""Logging HTTP proxy in front of the ``podctl model tunnel`` SSH forward.

A bare ``ssh -L`` forward is opaque: nothing on this side sees the requests
or the token counts. So the tunnel instead runs ``ssh -L`` to a throwaway
local port and this proxy in front of it, on the port the user asked for:

    client -> TunnelProxy (this module) -> ssh -L backend -> pod :8000

For every POST (and for the generation paths regardless of method) the
proxy logs, to stderr:

  * on receipt, the latest message -- the last entry of ``messages`` (chat
    completions and Anthropic ``/v1/messages``), the last entry of
    ``input`` (Responses API), or ``prompt`` (legacy completions);
  * once the response is complete, the reasoning / output / prompt / total
    token counts from the response ``usage`` block and the generation
    rate (output tokens / elapsed seconds, so ``tok/s`` includes the
    reasoning tokens -- they are generated too).

Usage shapes are normalised across the OpenAI chat/completions API
(``prompt_tokens``/``completion_tokens``), the Responses API
(``input_tokens``/``output_tokens``) and the Anthropic messages API
(``input_tokens``/``output_tokens``).

Streaming responses are forwarded chunk-by-chunk as they arrive (not
buffered). OpenAI-style chat/completions streams get a trailing ``usage``
chunk by setting ``stream_options.include_usage`` on requests that didn't
already set it; without that, streamed responses carry no token counts
at all. Anthropic and Responses streams report usage in their final
events, which the proxy accumulates. Everything else passes through
untouched, and ``--no-log`` disables both lines.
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
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text") \
                    and isinstance(part.get("text"), str):
                parts.append(part["text"])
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


def _first_int(mapping: dict, keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if (value := _as_int(mapping.get(key))) is not None:
            return value
    return None


def usage_from_block(u) -> TokenUsage | None:
    """``TokenUsage`` from a bare ``usage`` object, any API flavour."""
    if not isinstance(u, dict):
        return None
    details = u.get("completion_tokens_details") or u.get("output_tokens_details")
    reasoning = _as_int(details.get("reasoning_tokens")) if isinstance(details, dict) else None
    if reasoning is None:
        reasoning = _as_int(u.get("reasoning_tokens"))
    prompt = _first_int(u, ("prompt_tokens", "input_tokens"))
    completion = _first_int(u, ("completion_tokens", "output_tokens"))
    total = _as_int(u.get("total_tokens"))
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    if prompt is None and completion is None and total is None and reasoning is None:
        return None  # an empty usage object: nothing learned yet
    return TokenUsage(prompt, completion, total, reasoning)


def usage_from_payload(payload) -> TokenUsage | None:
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


def _merge_usage(base: TokenUsage | None, extra: TokenUsage | None) -> TokenUsage | None:
    """Overlay ``extra``'s reported fields onto ``base`` (for streamed APIs
    that report prompt and output counts in separate events)."""
    if extra is None:
        return base
    if base is None:
        return extra
    prompt = extra.prompt_tokens if extra.prompt_tokens is not None else base.prompt_tokens
    completion = extra.completion_tokens if extra.completion_tokens is not None else base.completion_tokens
    total = extra.total_tokens if extra.total_tokens is not None else base.total_tokens
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        reasoning_tokens=extra.reasoning_tokens if extra.reasoning_tokens is not None else base.reasoning_tokens,
    )


def usage_from_event(payload) -> TokenUsage | None:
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


def _truncate(text: str, limit: int = MAX_MESSAGE_LOG) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"


# ---------------------------------------------------------------- logging --
def is_chat_path(path: str) -> bool:
    return urlsplit(path).path.rstrip("/").endswith("/chat/completions")


def is_generation_path(path: str) -> bool:
    """Any generation endpoint the proxy knows how to read: OpenAI chat and
    legacy completions, Anthropic messages, and the Responses API."""
    p = urlsplit(path).path.rstrip("/")
    return p.endswith(("/chat/completions", "/completions", "/messages", "/responses"))


def is_completion_path(path: str) -> bool:
    return is_generation_path(path)


def should_log(method: str, path: str) -> bool:
    """Log every POST (whatever endpoint the client picks) and generation
    paths regardless of method; plain GETs like /v1/models stay silent."""
    return method.upper() in {"POST", "PUT", "PATCH"} or is_generation_path(path)


def format_request_log(method: str, path: str, body, job_id: str | None = None) -> str:
    line = f"-> {method} {urlsplit(path).path}"
    if job_id:
        line += f"  job={job_id}"
    if (msg := latest_message(body)) is not None:
        line += f"  latest message: {_truncate(msg)!r}"
    return line


def format_completion_log(method: str, path: str, usage: TokenUsage | None, elapsed_s: float,
                          job_id: str | None = None) -> str:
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


def prepare_forward_body(body: bytes, path: str) -> tuple[bytes, bool]:
    """Return ``(body to forward, is_stream)`` for a request.

    Streaming OpenAI-style requests get ``stream_options.include_usage``
    so the upstream reports token counts in a final chunk; other
    requests are forwarded byte-for-byte. Anthropic / Responses streams
    report usage in their final events without any such flag.
    """
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        return body, False
    if not isinstance(parsed, dict) or parsed.get("stream") is not True or not is_generation_path(path):
        return body, False
    if not is_chat_path(path) and not path.rstrip("/").endswith("/completions"):
        return body, True  # streamed, but usage arrives without a flag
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

    def _read_body(self) -> bytes:
        """Request body, decoding chunked transfer-encoding if needed.

        ``BaseHTTPRequestHandler`` only understands Content-Length; some
        clients (Go's http package, curl -T, ...) send chunked bodies, and
        forwarding those undecoded would deliver an empty request upstream.
        """
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            chunks = []
            while True:
                size_line = self.rfile.readline(65536)
                try:
                    size = int(size_line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    break
                if size == 0:
                    while self.rfile.readline(65536) not in (b"\r\n", b"\n", b""):
                        pass  # trailers, up to the blank line
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.readline(65536)  # trailing CRLF after each chunk
            return b"".join(chunks)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        return self.rfile.read(length) if length else b""

    def _handle(self) -> None:
        server: TunnelProxy = self.server  # type: ignore[assignment]
        body = self._read_body()
        loggable = should_log(self.command, self.path)
        forward, is_stream = prepare_forward_body(body, self.path)
        job_id = self.headers.get("X-Orchestrator-Job-Id")
        if server.log_requests and loggable:
            try:
                server.say(format_request_log(self.command, self.path,
                                              json.loads(body) if body else None,
                                              job_id=job_id))
            except ValueError:
                server.say(format_request_log(self.command, self.path, None,
                                              job_id=job_id))

        started = time.monotonic()
        headers_sent = False
        streaming = False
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
                if self.command != "HEAD":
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
            if headers_sent and streaming:
                # Close out the chunked stream so the client sees a clean
                # end instead of hanging on an unterminated body.
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            if server.log_requests and loggable:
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
        if server.log_requests and loggable:
            server.say(format_completion_log(self.command, self.path, usage,
                                             time.monotonic() - started, job_id=job_id))

    def _relay_stream(self, resp: http.client.HTTPResponse) -> TokenUsage | None:
        """Forward SSE chunks as they arrive; accumulate any usage events.

        A truncated upstream stream (connection dropped before the terminal
        chunk -- e.g. the tunnel is torn down mid-generation) is treated as
        end-of-stream: the chunks already forwarded stay valid, and the
        caller still logs a completion line with whatever usage arrived.
        """
        usage: TokenUsage | None = None
        buf = b""
        while True:
            try:
                # read1 returns whatever is buffered instead of blocking
                # until 8192 bytes arrive, keeping streamed output live.
                chunk = resp.read1(8192)
            except http.client.IncompleteRead:
                break
            if not chunk:
                break
            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode("utf-8", "replace").strip()
                if text.startswith("data:") and not text[5:].strip() == "[DONE]":
                    usage = _merge_usage(usage, usage_from_sse_data(text[5:].strip()))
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

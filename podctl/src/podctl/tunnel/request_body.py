"""The body of a request on its way through the proxy: read from the client, prepared for the pod."""

from __future__ import annotations

import json
from email.message import Message
from io import BufferedIOBase

from .request_log import is_chat_path, is_generation_path


def read_body(headers: Message, rfile: BufferedIOBase) -> bytes:
    """Request body, decoding chunked transfer-encoding if needed.

    ``BaseHTTPRequestHandler`` only understands Content-Length; some
    clients (Go's http package, curl -T, ...) send chunked bodies, and
    forwarding those undecoded would deliver an empty request upstream.
    """
    if "chunked" in (headers.get("Transfer-Encoding") or "").lower():
        chunks = []
        while True:
            size_line = rfile.readline(65536)
            try:
                size = int(size_line.split(b";", 1)[0].strip(), 16)
            except ValueError:
                break
            if size == 0:
                while rfile.readline(65536) not in (b"\r\n", b"\n", b""):
                    pass  # trailers, up to the blank line
                break
            chunks.append(rfile.read(size))
            rfile.readline(65536)  # trailing CRLF after each chunk
        return b"".join(chunks)
    try:
        length = int(headers.get("Content-Length") or 0)
    except ValueError:
        length = 0
    return rfile.read(length) if length else b""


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

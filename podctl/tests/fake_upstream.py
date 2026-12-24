"""A model server that answers in the shapes of all supported APIs, streamed or not."""

import http.server
import json
import socket
import time
from typing import Any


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

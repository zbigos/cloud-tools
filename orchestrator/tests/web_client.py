"""Requests to a running web UI. The ``client`` fixture in ``conftest.py`` starts one."""

import http.client
import urllib.parse


def req(port: int, method: str, path: str, form: dict[str, str] | None = None) -> tuple[int, bytes]:
    """Status and body of the answer. ``form`` is sent the way a browser would."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    body = urllib.parse.urlencode(form) if form is not None else None
    conn.request(method, path, body=body,
                 headers={"Content-Type": "application/x-www-form-urlencoded"} if body else {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data

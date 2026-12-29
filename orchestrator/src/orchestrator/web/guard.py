"""Who may talk to the web UI, and what its forms may ask for.

The UI has no login: whoever can send it a request controls the daemon. It
listens on localhost, but the operator's browser is on localhost too, so any
web page could post forms to it (CSRF) or read it through a DNS name that
points at 127.0.0.1 (DNS rebinding). Browsers always say which host they mean
and, on a POST, which site they come from; that is enough to refuse both
without form tokens. Clients that send no ``Origin``, such as curl, still work.
"""

from __future__ import annotations

from email.message import Message
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TypedDict
from urllib.parse import urlsplit

from ..notifications import Channel
from ..paths import resolve_inside

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _host_name(netloc: str) -> str | None:
    """Lower-case host of ``host[:port]``, without brackets; None if malformed."""
    if not netloc or any(c in netloc for c in "/@?#\\ \t,"):
        return None
    try:
        parts = urlsplit(f"//{netloc}")
        parts.port  # noqa: B018 - raises on a bad port
        return parts.hostname
    except ValueError:
        return None


def refusal(method: str, headers: Message, bind_host: str = "") -> str | None:
    """Why this request must be refused, or None if it may proceed."""
    hosts = headers.get_all("Host") or []
    name = _host_name(hosts[0].strip()) if len(hosts) == 1 else None
    if name is None or name not in LOCAL_HOSTS | {bind_host.strip("[]").lower()}:
        return "The Host header does not name this server."
    if method in ("GET", "HEAD"):
        return None
    if (headers.get("Sec-Fetch-Site") or "").strip().lower() == "cross-site":
        return "Cross-site requests are not allowed."
    for origin in headers.get_all("Origin") or []:
        scheme, _, netloc = origin.strip().lower().partition("://")
        if scheme not in ("http", "https") or netloc != hosts[0].strip().lower():
            return "The Origin header does not match this server."
    return None


class GuardedHandler(BaseHTTPRequestHandler):
    """Checks every request, whatever its method, before a handler sees it."""

    def parse_request(self) -> bool:
        """Called by the standard library for every request. False means it was answered here."""
        if not super().parse_request():
            return False
        reason = refusal(self.command, self.headers, getattr(self.server, "bind_host", ""))
        if reason is None:
            return True
        self.close_connection = True
        try:  # read a small body, or the client may see a reset instead of the 403
            self.rfile.read(min(max(int(self.headers.get("Content-Length") or 0), 0), 65536))
        except ValueError:
            pass
        self.send_error(403, explain=reason)
        return False


class SubscriberFields(TypedDict):
    """Keyword arguments of ``Router.add_subscriber``."""
    name: str
    channel: Channel
    target: str | None
    events: tuple[str, ...]
    kinds: tuple[str, ...]
    min_progress_pct: int


def subscriber_fields(form: dict[str, str], multi: dict[str, list[str]],
                      chat_dir: Path) -> SubscriberFields:
    """``Router.add_subscriber`` arguments from the web form.

    A chat target is a file the daemon appends to, so the form may only name
    one inside ``chat_dir``.
    """
    channel, target = Channel(form["channel"]), form.get("target") or None
    if channel is Channel.CHAT:
        try:
            path = resolve_inside(chat_dir, target)
        except ValueError as e:
            raise ValueError(f"chat target must be a file name inside {chat_dir}: {e}") from None
        if path == chat_dir.resolve() or path.is_dir():
            raise ValueError(f"chat target must be a file name inside {chat_dir}, got {target!r}")
        target = str(path)
    return {"name": form["name"], "channel": channel, "target": target,
            "events": tuple(multi.get("events", ())), "kinds": tuple(multi.get("kinds", ())),
            "min_progress_pct": int(form.get("min_progress_pct") or 10)}

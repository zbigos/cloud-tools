"""Thin requests wrapper: timeouts, retries on idempotent calls, secret-safe errors."""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from . import __version__
from .credentials import Secret
from .providers.base import NotFound, OutcomeUnknown, ProviderError

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


class HTTPClient:
    """One API's base URL, timeout and retry policy."""

    def __init__(self, base_url: str, *, timeout: float = 30, retries: int = 3,
                 session: requests.Session | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = f"podctl/{__version__}"

    def request(self, method: str, path: str, *, secret: Secret, json: Any = None,
                params: dict[str, Any] | None = None) -> Any:
        """The parsed JSON answer, the text if it is not JSON, or None if it is empty.

        GET, HEAD and DELETE are retried on network errors and ``RETRY_STATUS``; other methods are
        sent once, because a second POST could create a second pod. Raises NotFound for 404,
        ProviderError for other error statuses, and OutcomeUnknown if no answer came.
        """
        url = path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"
        headers = {"Authorization": f"Bearer {secret.reveal()}"}
        idempotent = method.upper() in {"GET", "HEAD", "DELETE"}
        attempts = self.retries + 1 if idempotent else 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                r = self.session.request(method, url, headers=headers, json=json, params=params, timeout=self.timeout)
            except requests.RequestException as e:
                last_exc = e
                log.debug("%s %s failed (%s), attempt %d", method, url, type(e).__name__, attempt + 1)
            else:
                if r.status_code in RETRY_STATUS and attempt + 1 < attempts:
                    log.debug("%s %s -> %d, retrying", method, url, r.status_code)
                    ra = r.headers.get("Retry-After", "")
                    if ra.isdigit():
                        time.sleep(min(int(ra), 30))
                        continue
                else:
                    return self._handle(method, url, r, secret)
            time.sleep(min(2**attempt, 10))
        raise OutcomeUnknown(f"{method} {url}: {type(last_exc).__name__}: {last_exc}") from None

    @staticmethod
    def _handle(method: str, url: str, r: requests.Response, secret: Secret) -> Any:
        body = r.text.replace(secret.reveal(), "***")[:500]
        if r.status_code == 404:
            raise NotFound(f"{method} {url}: 404 not found", status=404, body=body)
        if r.status_code in (401, 403):
            raise ProviderError(
                f"{method} {url}: {r.status_code} unauthorized (key from {secret.source}); "
                f"check the key's permissions",
                status=r.status_code,
                body=body,
            )
        if not r.ok:
            raise ProviderError(f"{method} {url}: {r.status_code}: {body}", status=r.status_code, body=body)
        if not r.content:
            return None
        try:
            return r.json()
        except ValueError:
            return r.text

"""Questions for the model server behind an open tunnel: what it serves, how
large its context is, and whether it answers Anthropic requests."""

from __future__ import annotations

import http.client
import json
from dataclasses import dataclass
from typing import Any

from ..providers.base import ProviderError

PREFLIGHT_TIMEOUT = 180.0  # the first request can wait behind another client's long prompt


@dataclass(frozen=True)
class ServerFacts:
    """What the server says about itself; None for what it did not say."""

    served_name: str | None = None
    context: int | None = None  # tokens one request may use


def _request(port: int, method: str, path: str, *, api_key: str | None, body: dict[str, Any] | None = None,
             timeout: float = 30) -> tuple[int, str]:
    """(status, body) of a request to the tunnel. Raises ProviderError if there was no answer."""
    # http.client ignores HTTP_PROXY, which must not see traffic to localhost
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        response = conn.getresponse()
        return response.status, response.read().decode("utf-8", "replace")
    except TimeoutError:
        raise ProviderError(f"the model server didn't answer {path} within {timeout:.0f}s") from None
    except (OSError, http.client.HTTPException) as e:
        raise ProviderError(f"{method} {path} failed: {type(e).__name__}: {e}") from e
    finally:
        conn.close()


def _get_json(port: int, path: str, api_key: str | None) -> dict[str, Any]:
    """The JSON object at ``path``, or ``{}`` for anything else. Raises ProviderError on a 401."""
    status, text = _request(port, "GET", path, api_key=api_key)
    if status == 401:
        raise ProviderError(_key_problem(api_key))
    try:
        data = json.loads(text) if status == 200 else {}
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _key_problem(api_key: str | None) -> str:
    """What a 401 means, with and without a saved key."""
    if api_key:
        return "the pod rejected the API key saved for it in ~/.cache/podctl/serve.json"
    return "the pod wants an API key and none is saved here; was it started from another machine?"


def _positive(value: object) -> int | None:
    """``value`` if it is an int above zero, else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def server_facts(port: int, api_key: str | None) -> ServerFacts:
    """vLLM reports ``max_model_len`` in /v1/models. llama.cpp reports a slot's
    context in /props, already capped to what the model was trained for."""
    models = _get_json(port, "/v1/models", api_key).get("data")
    entry = models[0] if isinstance(models, list) and models and isinstance(models[0], dict) else {}
    context = _positive(entry.get("max_model_len"))
    if context is None:
        settings = _get_json(port, "/props", api_key).get("default_generation_settings")
        context = _positive(settings.get("n_ctx")) if isinstance(settings, dict) else None
    name = entry.get("id")
    return ServerFacts(name if isinstance(name, str) else None, context)


def preflight(port: int, model: str, api_key: str | None, *, timeout: float = PREFLIGHT_TIMEOUT) -> None:
    """One-token request on the endpoint Claude Code uses. Raises ProviderError."""
    status, text = _request(port, "POST", "/v1/messages", api_key=api_key, timeout=timeout, body={
        "model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]})
    if status == 200:
        return
    if status == 401:
        raise ProviderError(_key_problem(api_key))
    if status == 404:
        hint = f"the server has no Anthropic /v1/messages endpoint, or doesn't serve {model!r}"
    elif status == 502:
        hint = "the tunnel is up but nothing answers on the pod"
    else:
        hint = "the server refused a one-token request"
    raise ProviderError(f"{hint} (HTTP {status}): {' '.join(text.split())[:300]}")

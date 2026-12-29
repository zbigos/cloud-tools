"""One question to the model on a pod, over ssh."""

from __future__ import annotations

import json
import subprocess

from ..providers.base import ProviderError
from ..ssh import SSHTarget
from .pod_spec import PORT

ASK_MAX_TOKENS = 8192  # reasoning models can spend thousands of tokens thinking before they answer


def ask(t: SSHTarget, served_name: str, prompt: str, *, api_key: str | None,
        max_tokens: int = ASK_MAX_TOKENS) -> str:
    """One chat completion, via curl on the pod itself (no tunnel needed)."""
    body = json.dumps({"model": served_name, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": prompt}]})
    auth = '-H "Authorization: Bearer $VLLM_API_KEY"' if api_key else ""
    # key is read from the pod's own env, so it never travels on our command line
    cmd = (f"curl -sS --max-time 600 http://127.0.0.1:{PORT}/v1/chat/completions "
           f"-H 'Content-Type: application/json' {auth} -d @-")
    if api_key:
        cmd = f"VLLM_API_KEY=$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^VLLM_API_KEY=//p'); {cmd}"
    r = subprocess.run(t.base_args() + [cmd], input=body, capture_output=True, text=True)
    if r.returncode != 0:
        raise ProviderError(f"request failed: {r.stderr.strip()[-300:]}")
    try:
        choice = json.loads(r.stdout)["choices"][0]
        msg = choice["message"]
    except (ValueError, KeyError, IndexError):
        raise ProviderError(f"unexpected response: {r.stdout[:500]}") from None
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    out = (f"[reasoning]\n{reasoning}\n[answer]\n" if reasoning else "") + (msg.get("content") or "")
    if choice.get("finish_reason") == "length":
        # otherwise a reasoning model that runs out mid-thought just shows an empty [answer]
        out += (f"\n[stopped: hit the {max_tokens}-token limit"
                + (" while still reasoning" if reasoning and not msg.get("content") else "")
                + "; raise --max-tokens]")
    return out

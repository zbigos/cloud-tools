# tunnel

A port on this machine that leads to the model server on a pod, and logs what goes through.
`podctl model tunnel` and `podctl model claude` use it.

    client -> TunnelProxy -> ssh -L -> pod :8000

`open_tunnel` in `ssh_forward.py` sets up both parts. If ssh dies, it is restarted on the same
port. The proxy holds new requests for up to 10 seconds meanwhile, then answers 502.

| File | What it does |
|---|---|
| `ssh_forward.py` | runs `ssh -L`, restarts it, and opens the whole tunnel |
| `proxy.py` | the HTTP proxy: forwards requests, relays streams as they arrive, logs both ends |
| `request_body.py` | reads request bodies, and asks for token counts in streamed answers |
| `request_log.py` | the two log lines per request: latest message, then tokens and speed |
| `usage.py` | token counts from OpenAI, Responses and Anthropic answers |
| `ports.py` | a free local port, and waiting for one to open |

Before you change something:

- A request is never sent twice. The proxy only retries the connection, before anything is sent.
- Streams are passed on chunk by chunk. Don't buffer them.
- `ssh` runs in its own session, so that Ctrl-C in the terminal doesn't end the tunnel under a
  running `claude`.
- Logs contain the beginning of prompts. `model claude` writes them to a private file.

Tests: `test_tunnel_proxy.py`, `test_tunnel_logs.py`, `test_usage.py`, `test_ssh_forward.py` in
[`tests/`](../../../tests/).

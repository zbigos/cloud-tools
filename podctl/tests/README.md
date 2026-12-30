# tests

Tests of podctl. None of them talks to a cloud: they use the offline `fake` provider, mocked HTTP
for RunPod, and local stand-ins for `ssh`, `claude` and the model server.

```bash
make test                                       # both packages, from the repo root
python -m pytest podctl/tests/test_money.py     # one file
```

The tests that need a real `sshd` also need root, and the `shellcheck` one needs that program
(`pip install shellcheck-py`). They are skipped without them.

| File | What it covers |
|---|---|
| `test_cli_fake.py` | everyday commands: list, create, extend, creds |
| `test_money.py` | price limits, `price`, `extend --until` |
| `test_lost_pods.py` | no pod stays behind when a create call or a cleanup goes wrong |
| `test_events.py` | what `run --events` records |
| `test_exec_quoting.py` | how `exec` and `run` pass arguments to the remote shell |
| `test_config.py` | which config file is read, and that a named one must exist |
| `test_workload_ssh.py` | `podctl run` against a local `sshd` |
| `test_run_reconnects.py` | `podctl run` when its connection drops, the pod vanishes, or both |
| `test_credentials.py` | sources, scopes, no keys in output or config |
| `test_state.py` | `serve.json` survives parallel writers and damage |
| `test_runpod.py` | the RunPod client against mocked HTTP |
| `test_presets.py` | presets and overriding their sizing |
| `test_abliterated_presets.py` | the abliterated presets differ from `glimmer-1.5` only in the weights |
| `test_gpu_shapes.py` | picking a GPU |
| `test_pod_spec.py` | the pod `model up` asks for |
| `test_boot_script.py` | the pod scripts, run locally with fake engines |
| `test_follow_boot.py` | following the boot log |
| `test_ask.py` | `model ask` |
| `test_model_claude.py` | `model claude` as a real process |
| `test_tunnel_logs.py` | what the proxy reads from requests, and its log lines |
| `test_usage.py` | token counts and log lines of Claude Code's requests |
| `test_tunnel_proxy.py` | the proxy against a fake model server |
| `test_ssh_forward.py` | the tunnel survives a dying ssh |
| `conftest.py` | the fixtures `cloud` (CLI on the fake provider) and `ssh` (ssh stubbed out) |
| `fake_cloud.py` | the class behind the `cloud` fixture |
| `fake_pod.py` | fake `ssh` and `claude` commands and a stub model server |
| `real_ssh.py` | a real `sshd`, and a relay in front of it that can cut the connection |
| `fake_upstream.py` | a model server that answers in every supported API, streamed or not |

- A test must not touch `~/.cache/podctl`. If it runs `model up`, point `podctl.state.STATE_FILE`
  at `tmp_path`.
- Patch a function where it is used: `podctl.workload.run_detached` for `run`, `podctl.ssh.ssh_exec`
  for `exec`.

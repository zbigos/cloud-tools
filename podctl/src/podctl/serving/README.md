# serving

Everything behind `podctl model`: which model runs on which GPU, the pod that serves it, and
talking to it once it is up.

What `podctl model up NAME` does:

1. `presets.py` turns the name into a repo, an engine and its arguments.
2. `gpu_shapes.py` picks a GPU, unless the preset or `--shape` names one.
3. `pod_spec.py` describes the pod. Its entrypoint is [`scripts/serve.sh`](../scripts/), which
   downloads the model to the volume once and then starts the engine.
4. `boot.py` follows the log until the model answers.

The command itself is in [`cli/model.py`](../cli/).

| File | What it does |
|---|---|
| `presets.py` | loads the presets, resolves `extends`, applies `--context` and `--parallel` |
| `presets.json` | the presets themselves |
| `gpu_shapes.py` | the fewest GPUs that are big enough, then the cheapest |
| `pod_spec.py` | environment, ports, disk and API key of the pod |
| `boot.py` | the phase of a booting pod, and its log |
| `ask.py` | one chat request, run with curl on the pod |
| `sizing.py` | context size and parallelism as the engine will see them |
| `server_info.py` | asks a running server for its model and context, and sends a test request |
| `claude_code.py` | settings for Claude Code, and running it as a child process |

Before you change something:

- To add a model, edit `presets.json`. Mark a context size as estimated unless you measured it.
- Set context and parallelism through the `context` and `parallel` fields, not in `args`: each flag
  must end up in the command exactly once.
- `pod_spec.py` and `scripts/serve.sh` agree on the names of the `PODCTL_*` variables.
- API keys go to the pod in its environment, never on a command line.

Tests: `test_presets.py`, `test_gpu_shapes.py`, `test_pod_spec.py`, `test_boot_script.py`,
`test_follow_boot.py`, `test_ask.py`, `test_model_claude.py` in [`tests/`](../../../tests/).

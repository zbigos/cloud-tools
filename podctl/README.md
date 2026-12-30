# podctl

Small Python library + CLI for renting cloud compute: list capacity shapes and prices,
see what you're running and what it costs, check balance, create/destroy instances, and
run one-shot workloads over SSH. RunPod is implemented against its **v2 REST API**
(`api.runpod.io/v2`). Other providers plug in behind the same interface.

## Install

```bash
make -C .. install               # podctl and the orchestrator; or only podctl: pip install -e '.[keyring]'
ssh-keygen -t ed25519            # if you don't have ~/.ssh/id_ed25519 yet
```

## Credentials

Keys are **scoped**: a *read* key for listing/balance/catalog, a *write* key for
create/destroy. Mutations never use the read key. A read call may fall back to the
write key if there's no read key, and logs that it did. The write key isn't looked up
until you actually mutate something.

Lookup order (configurable): `env` → `keyring` → `command`. **Keys are never read from
the config file**; podctl refuses to load a config that contains one.

| source  | read                         | write                                        |
|---------|------------------------------|----------------------------------------------|
| env     | `RUNPOD_READ_KEY`            | `RUNPOD_WRITE_KEY` or `RUNPOD_API_KEY`       |
| keyring | `podctl` / `runpod:read`     | `podctl` / `runpod:write`                    |
| command | `read_command` in config     | `write_command` in config (`op read …`, `pass show …`) |

```bash
podctl creds set runpod --scope write   # prompts (no echo, no shell history), stores in keychain
podctl creds status                     # shows WHERE each key comes from, never the value
```

In the RunPod console, create one **Read Only** key and one **All** (or restricted
with `pods:write`) key. A 403 means the key lacks a scope (`catalog:read`,
`billing:read`, `pods:read`, `pods:write`).

## Config (optional): `~/.config/podctl/config.toml`

```toml
default_provider = "runpod"
credential_sources = ["env", "keyring", "command"]

[providers.runpod]
default_image   = "python:3.12-slim"
ssh_private_key = "~/.ssh/id_ed25519"
max_cost_per_hr = 1.0        # refuse anything pricier, or whose price can't be checked
# cloud = "SECURE"           # or COMMUNITY (GPU)

[providers.runpod.credentials]
# write_command = "op read op://Private/RunPod/write-key"
```

## CLI

```bash
podctl shapes --kind cpu                 # capacity shapes + $/hr (available only; --all for all)
podctl ls                                # your pods, status, $/hr, ssh endpoint, total burn
podctl balance                           # balance, burn rate, runway
podctl create --shape cpu3c-2            # asks for confirmation, shows price
podctl ssh <id>
podctl exec <id> -- python3 -c "print(1, 2)"   # several arguments arrive exactly as given
podctl exec <id> -- 'nproc && free -g'         # a single argument is a shell line
podctl destroy <id>                      # asks; -y to skip
podctl --json ls                         # anything as JSON
podctl price "gpu:NVIDIA A40:2"          # $/hr of one shape, counting GPUs

# one-shot: create → upload → run → download → destroy (always destroys, even on Ctrl-C)
podctl run --shape cpu3c-4 --upload ./job --download out ./results -- 'python3 main.py'
```

Shape ids: CPU `<flavor>-<vcpus>` (`cpu3c-2`, `cpu5c-8`; vCPUs are powers of two ≥ 2),
GPU `gpu:<id>[:count]`.

Safety rails:

- Every create shows the price and asks. `max_cost_per_hr` in the config is a cap; when
  the price is unknown podctl refuses unless you add `--allow-unknown-price`.
  `model up --max-price` works the same way, for pinned and explicit shapes too.
- `run` destroys its pod whatever happens: errors, Ctrl-C, SIGTERM, a closed terminal, or
  a create call that timed out but went through (every pod gets a unique name before the
  call, so it can be looked up). If the destroy itself fails you get the exact command.
- A dropped SSH connection doesn't end a `run`: see [below](#when-the-connection-drops).
- `create` and `model up` leave the pod running when something fails after the create, and
  end by telling you its id and how to destroy it.

Auto-stop: `--max-runtime 4h` makes the provider **stop** the pod after 4h. Stopping
wipes everything outside your volume, so it looks a lot like a destroy. There's no
auto-stop unless you ask for one (or set `default_max_runtime = "4h"` in config); `run`
is the exception and uses 2h, in case your laptop dies mid-run. `create` and
`model up` say up front which one you're getting, and `podctl ls` shows it.

```bash
podctl extend <id>          # current auto-stop, hours and cost so far
podctl extend <id> 2h       # push the auto-stop back 2h; prints +cost and total
podctl extend <id> --never  # remove it
podctl extend <id> --until 2027-01-31T18:00:00Z -y   # exactly then, earlier or later
```

### When the connection drops

`podctl run` starts your command detached on the pod, and follows its output over SSH. If the
connection breaks, it connects again and goes on at the byte where it stopped. It says so on
stderr. A transfer that breaks starts over. It gives up, and destroys the pod as after any other
error, when the pod is gone or was restarted, or when its auto-stop has passed. If the provider
doesn't answer either, it waits 10 minutes longer, and without an auto-stop 30 minutes in all.

- **`--max-runtime` still counts, and `run` uses 2h if you don't set it.** For a long job, set it
  well above what the job needs. `podctl extend` works while the job runs.
- podctl itself must stay up. If your machine dies, nobody follows the job, and the pod runs until
  its auto-stop.
- The command's stdin is empty, and its stderr arrives on stdout, in the order it was written.
- The output is also kept on the pod, in `~/.podctl/run-<id>/output`, so it needs disk space there.
- The run is over when the command ends, even if it left something running in the background.
- A download that couldn't be completed is in a folder called `<name>.partial-…`, never under its
  own name.

`podctl exec` and `podctl ssh` end with their connection.

### Driving `podctl run` from a program

`podctl run --events FILE` appends one JSON object per line, flushed as it happens, each
with `event` and `ts` (UTC). Parse this, never the text output: nothing the remote command
prints can get into the file.

| event | fields | |
|---|---|---|
| `started` | `pid` | podctl is running; nothing has been requested yet |
| `creating` | `name` | about to call the provider: from here on a pod may exist |
| `created` | `id`, `name`, `shape`, `cost_per_hr`, `stop_at` | |
| `uploading`, `running`, `downloading` | | |
| `exit` | `rc` | of the remote command |
| `destroying`, `destroyed` | `id` | `destroyed` means the provider confirmed it |
| `destroy_failed` | `id`, `error` | the pod may still bill; `id` is null if we couldn't even look |
| `error` | `kind`, `message` | worth retrying: `capacity`, `provider` (429, 5xx, network), and `limit` (the account's vCPU or GPU limit) once something else has stopped. `other` isn't |
| `finished` | `rc` | always the last line; if it's missing, podctl was killed |

`--download REMOTE LOCAL` can be given several times. A `--name` that is already taken is refused.

SSH: for non-RunPod images, podctl sets the container entrypoint to a small bootstrap
script that installs/starts `sshd` with your public key (Debian/Ubuntu/Alpine). That
adds about 20–40 s of boot time. Each pod gets its own `known_hosts` file under
`~/.cache/podctl/` (trust on first use per pod, strict afterwards), since pod IP:port
pairs get reused.

## Serving models (vLLM or llama.cpp on GPU pods)

```bash
podctl model list                       # presets: glimmer, glimmer-fp8, glimmer-1.5, glimmer-1.5-{720kctx,1.8Mctx,8.7Mctx,18.2Mctx,37.2Mctx}, glimmer-1.5-abliterated, glimmer-1.5-abliterated-{720kctx,1.8Mctx}, glm-5.2-fp8 (+ hf:<org>/<repo>)
podctl model up glimmer                 # cheapest available GPU that fits, single GPU preferred
podctl model ask <id> "hello"           # one request, via ssh (no tunnel)
podctl model tunnel <id>                # http://localhost:8000/v1 for any OpenAI client
podctl model claude <id>                # Claude Code on the pod's model (see below)
podctl destroy <id>                     # the weights stay on the volume for next time
```

`model tunnel` puts a logging proxy in front of the SSH forward: it prints each
request's latest message to stderr, then after the response its reasoning/output token
counts and tok/s. Chat, completions, Anthropic `/v1/messages`, and Responses `/v1/responses`
requests are all logged (streamed responses are forwarded live; the proxy asks the
upstream for a trailing `usage` chunk so the counts exist). `--no-log` silences both lines.
If ssh dies, the tunnel restarts it on its own; requests made meanwhile wait up to 10 s before
they get a 502. A request that was already running when ssh died is lost.

Every `model up` starts a fresh pod whose entrypoint (1) starts sshd, (2) downloads the model to
`/workspace/models/<org>/<repo>` unless a `.podctl-complete` marker says it's already there, then
(3) serves it on :8000 with the preset's engine: `vllm serve`, or `llama-server` for GGUF presets
(those download only the files they need). It runs on the pod, so closing your laptop doesn't
interrupt it; `podctl model status|logs <id>` shows where it is. On failure the pod stays up so
you can `podctl ssh` in; destroy it when done.

The API is private by default (SSH tunnel only). `--public` also exposes it through
RunPod's HTTPS proxy with a random API key stored in `~/.cache/podctl/serve.json` (0600).
`podctl destroy` removes the pod's entry. A damaged file is kept as `serve.json.bad-<time>`.
Gated models: set `HF_TOKEN` or `podctl creds set huggingface --scope read`.
No auto-stop unless you pass `--max-runtime` (see above).

Presets live in [`serving/presets.json`](src/podctl/serving/), not in code. A preset may `extends`
another and override only `vram_gb`, `served_name`, `shape`, `context`, `parallel`, etc. `model up`
uses a preset's pinned `shape` under `--shape auto`; an explicit `--shape` still wins.

`glimmer-1.5` (Muse Glimmer 1.5 30B) runs on llama.cpp, since vLLM doesn't support it
yet. It uses Meta's Q4_K GGUF with the vision projector and the DFlash draft model for
speculative decoding, using the `llama-server` flags from Meta's getting-started guide, a
128k context, and Meta's recommended sampling (temp 1.0, top-p 0.95, top-k 64). It needs
about 20 GB of disk and asks for a 32 GB GPU. Pass engine flags with `--engine-arg`
(`--vllm-arg` still works); they go after the preset's, so they override it, e.g.
`--engine-arg=-c --engine-arg=32768` for a 24 GB card. It uses the rolling
`ghcr.io/ggml-org/llama.cpp:server-cuda` image, because Glimmer 1.5 vision support
landed in llama.cpp master on 2026-12-18 and isn't in a tagged release yet. Video input
also needs `ffmpeg` on the pod, and that image doesn't include it.

All `glimmer-1.5` presets set `--kv-unified` and raise `--cache-ram` (32 GiB+,
engine default 8 GiB): with an explicit `--parallel`, llama.cpp otherwise disables
unified KV, splits `-c` per slot, and long prompts thrash the host-RAM prompt cache.
With unified KV, slots share the full `-c` pool and the prompt cache. Long-context
variants bake in `-c`, `--parallel` and `--cache-ram`, pinned to a shape (one pod;
`18.2Mctx`/`37.2Mctx` are 2/4 GPUs in that pod, not separate nodes). The context is the
largest value with 4 GiB headroom, at the measured KV cost of ~31.7 KiB/token and
22 GiB fixed overhead: `glimmer-1.5-720kctx` (L40S 48 GB, 720,896, 2 slots),
`glimmer-1.5-1.8Mctx` (A100 80 GB PCIe, 1,785,856, 4 slots),
`glimmer-1.5-8.7Mctx` (B300 288 GB, 8,658,944, 4 slots),
`glimmer-1.5-18.2Mctx` (2× B300, 18,186,240, 8 slots) and `glimmer-1.5-37.2Mctx`
(4× B300, 37,240,832, 8 slots). Override with `--context` / `--parallel`. Only the
L40S figure is measured; the rest are extrapolations of that KV rate, and the
multi-GPU tiers are experimental. For rent-and-kill job runs, add
`--max-runtime 30m` (provider-side auto-stop) and `podctl destroy <id>` when done;
prompt cache is in host RAM, so it does not survive the pod.

`glimmer-1.5-abliterated` and its `720kctx` and `1.8Mctx` tiers are `glimmer-1.5` with refusals
removed (`mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF`, a community edit). Only the main model
file differs: the vision projector, draft model, flags and sizing are the same. Not run on a real
pod yet.

## Use it with Claude Code

```bash
podctl model claude <id>                         # tunnel + Claude Code in one terminal
podctl model claude <id> -- -p "fix the tests"   # everything after -- goes to claude
```

This checks that the pod is ready, opens the tunnel on a free local port (or `--local-port`),
sends a one-token test request and starts `claude`. When Claude Code exits, the tunnel closes and
podctl exits with the same code. **The pod keeps running and billing**: podctl prints its price
and the `podctl destroy` command. Requests are logged to `~/.cache/podctl/logs/`, not to the screen.

With two terminals:

```bash
podctl model tunnel <id>                          # terminal 1: localhost:8000 -> pod

eval "$(podctl model claude <id> --print-env)"    # terminal 2
claude
```

`--print-env` prints the pod's API key if it has one. The shortest version by hand is below, but
then Claude Code assumes a 1M-token context and uses its own names for the small and subagent models:

```bash
ANTHROPIC_BASE_URL=http://localhost:8000 ANTHROPIC_AUTH_TOKEN=dummy ANTHROPIC_MODEL=muse-glimmer-1.5 claude
```

- An `env` block in your Claude Code settings beats exported variables. `model claude` also passes
  its values through `claude --settings`, so it isn't affected; the two-terminal version is.
- Context size: `--context`, else what the server reports, else what `model up` recorded. The
  server comes first because llama.cpp caps a slot to the context the model was trained for, which
  can be less than a preset's pool.
- Replies are capped at an eighth of the context, between 4096 and 32000 tokens (`--max-output`).
- With the `glimmer-1.5` presets all slots share one context pool, so subagents share it with the
  main conversation. Several long ones at once can fill it.

Not tested yet on a real pod: tool use with Glimmer, vLLM presets, and long first prompts, which
may take longer to process than Claude Code's streaming idle timeout allows. The command itself is
tested against a stub server, also with the real `claude` (2.1.356).

## Library

```python
from podctl import connect, Kind, InstanceSpec
rp = connect("runpod")
print(rp.balance())
cheap = min((s for s in rp.list_shapes(Kind.CPU) if s.available), key=lambda s: s.price_per_hr)
pod = rp.create_instance(InstanceSpec(shape=cheap.id, image="python:3.12-slim",
                                      ssh_public_key=open("/home/me/.ssh/id_ed25519.pub").read(),
                                      max_runtime_s=3600))
rp.wait_for(pod.id)
rp.destroy_instance(pod.id)
```

## Working on podctl

See [`src/podctl/`](src/podctl/) for the layout of the code, [`providers/`](src/podctl/providers/) for
adding a provider, and [`tests/`](tests/) for running the tests. `podctl -p fake ...` is a dry run.

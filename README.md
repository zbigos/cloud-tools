# cloud-tools

Tools for renting and driving cloud compute.

## Install

```bash
make install
```

This makes a venv in `.venv` and links `podctl`, `orchestrator` and `cloudctl` into `~/.local/bin`. They then work from any folder, with nothing to activate. After a `git pull` there is nothing to do, unless a `pyproject.toml` changed: then run it again.

## podctl

[`podctl/`](podctl/) is a Python library and CLI for working with cloud GPU/CPU providers. RunPod is implemented, against its v2 API, and other providers plug in behind the same interface.

- List capacity shapes and prices, your running instances and what they cost, and your balance.
- Create and destroy instances, with price confirmation, a $/hr cap and provider-side auto-stop.
- Run one-shot workloads over SSH: create, upload, run, download, destroy.
- Serve LLMs with vLLM on GPU pods, with weights cached on a persistent volume.
- Keep read and write API keys separate, loaded from env vars, the OS keyring or a password-manager command.

```bash
export RUNPOD_READ_KEY=...      # read-only key
podctl shapes --kind cpu
podctl balance
podctl run --shape cpu3c-2 -- 'nproc && python3 -c "print(42)"'
```

See [`podctl/README.md`](podctl/README.md) for credentials, configuration, model serving and adding providers.

## orchestrator

[`orchestrator/`](orchestrator/) is a daemon with a web UI that runs two kinds of jobs. CPU jobs run a command on a fresh pod, through `podctl run`. ML jobs run an agent in a local sandbox against a model you serve, and agents can start CPU jobs and other agents.

- A dollar budget per agent covers the pods it starts, and the provider's auto-stop enforces it.
- Everything is kept in one SQLite file, so the daemon can be restarted at any time without disturbing jobs.
- It needs only the Python standard library.

See [`orchestrator/README.md`](orchestrator/README.md).

## Where things are

Every folder has a README that says what each file in it does.

| Folder | What is in it |
|---|---|
| [`podctl/`](podctl/) | The cloud client: user guide, [source](podctl/src/podctl/), tests |
| [`orchestrator/`](orchestrator/) | The daemon: user guide, [source](orchestrator/src/orchestrator/), tests |
| [`docs/`](docs/) | [Runbook](docs/runbook.md) for when something goes wrong, and the [security model](docs/security.md) |
| [`experiments/`](experiments/) | Real jobs used to try the system out |
| [`scripts/`](scripts/) | Checks that `make check` runs |

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
make setup
make check      # lint, docstrings, file sizes, READMEs, types, and all tests in parallel
```

The sandbox tests need `bwrap`, and the SSH tests need root and `sshd`. Without them they are skipped. Conventions, including the 350-line file limit, are in [`CLAUDE.md`](CLAUDE.md).

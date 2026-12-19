# cloud-tools

Tools for renting and driving cloud compute.

## podctl

[`podctl/`](podctl/) is a Python library and CLI for working with cloud GPU/CPU providers. RunPod is implemented, against its v2 API, and other providers plug in behind the same interface.

- List capacity shapes and prices, your running instances and what they cost, and your balance.
- Create and destroy instances, with price confirmation, a $/hr cap and provider-side auto-stop.
- Run one-shot workloads over SSH: create, upload, run, download, destroy.
- Serve LLMs with vLLM on GPU pods, with weights cached on a persistent volume.
- Keep read and write API keys separate, loaded from env vars, the OS keyring or a password-manager command. Keys never go in the config file.

```bash
cd podctl
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[keyring]'

export RUNPOD_READ_KEY=...      # read-only key
podctl shapes --kind cpu
podctl balance
podctl run --shape cpu3c-2 -- 'nproc && python3 -c "print(42)"'
```

See [`podctl/README.md`](podctl/README.md) for credentials, configuration, model serving and adding providers.

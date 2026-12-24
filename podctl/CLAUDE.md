# podctl

Library plus a thin click CLI. Logic goes in the library, and `cli/` only parses, asks and prints.
Every folder has a README that lists its files and what to watch out for: read it first, and
update it when you add, rename or remove a file.

- **Providers** implement `providers/base.py`. Anything provider-specific goes in
  `extra` or `provider_options`, never in the shared models. `providers/fake.py` is the
  reference, so give it every new provider method too.
- **Credentials**: reads use the read key, changes need the write key. Never log, print
  or store a key, and never read one from the config file. Only `http.py` calls `.reveal()`
  on a cloud key.
- **Creating a pod** always goes through `_guard_cost` (`cli/money.py`). If anything fails after the
  create call, destroy the pod or print the exact `podctl destroy <id>` command.
- **Output**: data to stdout, progress to stderr. Every listing command supports `--json`,
  and the orchestrator depends on it, so treat field names as an API.
- **Local state** (`serve.json`) goes through `state.py`, which locks and replaces the file. It
  holds pod API keys: pass them in the environment or a 0600 file, never on a command line.
- **Presets** live in `serving/presets.json`. Mark a context size as estimated unless it was measured.
- **Pod scripts** in `src/podctl/scripts/` must pass shellcheck and run in images without Python.

Try things without spending money:

```bash
FAKE_WRITE_KEY=x FAKE_READ_KEY=x podctl -p fake shapes
```

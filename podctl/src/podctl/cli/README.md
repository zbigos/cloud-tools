# cli

The `podctl` command. Commands parse options, ask before they spend money, and print. The work
is done by the library around this folder.

`app.py` holds the root command and adds all the others to it. Each command gets a `Ctx` (from
`common.py`) with the config, the provider and the output mode.

| File | What it does |
|---|---|
| `app.py` | the root command, its global options, and turning library errors into one line |
| `catalog.py` | `shapes`, `volumes`, `providers` |
| `instances.py` | `ls`, `show`, `create`, `destroy`, `stop`, `start` |
| `remote.py` | `ssh`, `exec`, `run` |
| `money.py` | `balance`, `price`, `extend`, and the price check before every create |
| `model.py` | `model list`, `up`, `status`, `logs`, `ask`, `info` |
| `model_tunnel.py` | `model tunnel` and `model claude` |
| `creds.py` | `creds status`, `set`, `delete` |
| `pod_options.py` | the options `create` and `run` share, and the spec made from them |
| `common.py` | `Ctx`, tables, money, durations, SSH keys |
| `__main__.py` | `python -m podctl.cli` |

Rules:

- A command that creates a pod calls `_guard_cost` first. What comes after the create runs inside
  `still_billing`, so that every error ends with the destroy command. `run` destroys the pod itself.
- Data goes to stdout, progress and questions to stderr. Listings support `--json` through `o.emit`.
- The docstring of a command is its help text.
- To add a command, write it in the file of its group and add it to the list in `app.py`
  (`model` and `creds` have their own groups).

Tests: `test_cli_fake.py`, `test_money.py`, `test_exec_quoting.py` in [`tests/`](../../../tests/).

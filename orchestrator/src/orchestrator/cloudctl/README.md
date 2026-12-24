# cloudctl

The `cloudctl` command: look at the daemon's jobs and steer it from the terminal.
[The user guide](../../../README.md#cloudctl) lists the commands.

It works on the database directly, not through the web server, so most commands also work while no
daemon is running. The daemon notices changes on its next tick. Only `restart` talks to the process,
with a signal.

| File | What it does |
|---|---|
| `main.py` | The parser, and the order of the commands in `--help` |
| `jobs.py` | `jobs`, `show`, `wait`, `resume`, `budget` |
| `trace.py` | `trace`: which turns to show, and in which form |
| `trace_text.py` | The text that `trace` prints |
| `archive.py` | `archive`, `unarchive` |
| `daemon.py` | `state`, `settings`, `scheduler`, `restart` |
| `common.py` | Opens the database that `--db` names |

To add a command, write `cmd_<name>(args) -> int`, which returns the exit code, and `add_<name>(sub)`,
which registers it, and add the second one to `COMMANDS` in `main.py`. `--db` is added to every
command there.

Installed as `orchestrator.cloudctl:main`, and run by the tests as `python -m
orchestrator.cloudctl.main`. Tests: `test_cloudctl*.py`, `test_money_view.py`.

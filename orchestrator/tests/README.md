# tests

Tests of the orchestrator. Nothing here reaches a real provider or needs a key.

```bash
python -m pytest orchestrator/tests                          # from the repo root
python -m pytest orchestrator/tests/test_store.py -k pods    # one file, one subject
```

A test file is named after what it tests: `test_deadlines.py` is about `money/deadlines.py`. The
tests of agents are `test_agent_*.py` and `test_prompt_*.py`, those of the pipeline
`test_cookbook_*.py`. `data/` holds a database schema of an older version, for `test_migrations.py`.

These files help the tests:

| File | What it offers |
|---|---|
| `conftest.py` | Fixtures: `app`, `client` (the app behind a web server), `db` (for `cloudctl`). Makes `podctl` use its offline provider in every test |
| `job_helpers.py` | Jobs in the state a test needs |
| `web_client.py` | `req`: a request to the server of the `client` fixture |
| `agent_helpers.py` | Agents that replay canned replies, and a sandbox that confines nothing |
| `prompt_helpers.py` | Renders stage prompts, and finds the examples in them |
| `cookbook_helpers.py` | `needs_pil`: skips a test where Pillow or NumPy is missing |
| `fake_podctl.py` | A `podctl` command with a pretend cloud in a directory |
| `cpu_app.py` | The app, running CPU jobs through `fake_podctl.py` |
| `daemon_process.py` | The real daemon as a process, to kill and restart |
| `sim_cloud.py` | A whole cloud with its own clock, for tests about money |

## Which one for a CPU job?

- `cpu_app.py`: real processes and files, for what can go wrong with a job. Set how the cloud
  misbehaves with `CpuApp(tmp_path, no_capacity=1)`, and stop podctl at a phase with `podctl.hold`.
- `sim_cloud.py`: no processes and no waiting, so hours pass in milliseconds. After every step it
  checks that no budget can be overrun.
- `daemon_process.py`: for crashes and restarts. The slowest, so only for what needs a real daemon.
- `test_real_podctl.py` runs the real `podctl` command with its offline provider. It shows that the
  two packages still understand each other.

## Rules

- Don't sleep. Use `tick_until`, `wait_until` or the simulated clock.
- The sandbox tests need `bwrap` and are skipped without it.
- Tests that share an expensive fixture get an `xdist_group`, so that one worker runs them.

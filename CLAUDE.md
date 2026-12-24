# cloud-tools

Two Python packages. `podctl/` rents and drives cloud pods. `orchestrator/` is a
daemon that queues CPU jobs and ML-agent jobs and runs CPU jobs through `podctl`.
Read the package's own `CLAUDE.md` before changing it. Every folder has a README that
says what each file does: read it to find your way, instead of opening files one by one.

## Commands

```bash
make setup                 # once, inside a venv
make check                 # lint, sizes, READMEs, types, tests: run before calling work done
make test                  # all tests in parallel
python -m pytest path/to/test_file.py -k name    # inner loop: one file, no workers
```

If several agents share the machine, use `make test WORKERS=2`.
The sandbox tests need `bwrap` and the SSH tests need root and `sshd`. They are
skipped without them, so say in your report if anything was skipped.

## Money

- Never create, extend or destroy a real pod unless the user asked for it in this
  session. Tests use the fake provider (`podctl -p fake`) or a fake `podctl` script.
- Any code path that creates a pod needs a price check, a provider-side auto-stop,
  and a destroy on every failure path.

## Safety

- Everything an agent sends is untrusted: paths, job specs, output. Resolve its paths
  through `orchestrator/src/orchestrator/paths.py`, and never follow symlinks from its workspace.
- Workload output is untrusted too. Never read pod ids or job phases from it.

## Code

- Files: aim for 250 lines, 350 is the limit (`make size` enforces it). Split by
  responsibility, not by line count.
- Type hints everywhere: every function is fully annotated and `make types` passes. Use
  precise types, not `Any`.
- Docstrings on every module, public class, function and method outside the tests. Say what
  the signature doesn't: the effect, units, errors. Don't restate the name.
- New file? Add it to the table in its folder's README (`make readmes` checks).
- The packages talk through JSON (`podctl --json`, `podctl run --events`), never by
  parsing text meant for people.
- `orchestrator` stays stdlib-only and never imports `podctl`.
- A bug fix comes with a test that fails without it.
- Don't sleep in tests. Poll with a short interval, or inject the clock.
- Changing a flag, default or file name? Update the README in the same commit.

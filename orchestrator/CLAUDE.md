# orchestrator

A daemon (scheduler thread, agent threads, web UI) over one SQLite file. Stdlib only.
`src/orchestrator/README.md` is the map, and every folder has a README. Read the one of the
folder you change.

- **Job state** changes only through `OrchestratorApp._transition`, which checks
  `ALLOWED_TRANSITIONS` and notifies. Don't call `store.update_status` from new code.
- **The daemon can die at any moment.** Write down what you are about to do before
  doing it, and make startup able to finish or undo it.
- **Agents are untrusted.** They choose tool arguments, file names, job specs and
  symlinks. Validate on the host side, with `paths.py`, and copy only regular files out of a
  workspace.
- **Tools**: `src/orchestrator/agent/tools/README.md` says how to add one. A tool, its docs
  (one per prompt variant) and its limits stay in step, and a job is only told about tools
  it may use.
- **Prompts are code.** Don't edit one to work around a runtime bug. Fix the runtime,
  or add a variant and compare them.
- **Database**: a schema change is a new entry in `MIGRATIONS` (`store/db_schema.py`), and a
  test that opens a database from the previous version.
- **Tests** use a fake backend and a fake `podctl` script (`tests/README.md`). Nothing here may
  reach RunPod.
- `cookbook/toolkit/` holds standalone scripts, run with `python -I`. `cookbook/prompts/` is being
  A/B tested: don't edit it in passing. Both have a README with the traps.

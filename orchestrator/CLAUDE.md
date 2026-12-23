# orchestrator

A daemon (scheduler thread, agent threads, web UI) over one SQLite file. Stdlib only.

- **Job state** changes only through `OrchestratorApp._transition`, which checks
  `ALLOWED_TRANSITIONS` and notifies. Don't call `store.update_status` from new code.
- **The daemon can die at any moment.** Write down what you are about to do before
  doing it, and make startup able to finish or undo it.
- **Agents are untrusted.** They choose tool arguments, file names, job specs and
  symlinks. Validate on the host side, and copy only regular files out of a workspace.
- **Tools**: a tool has a handler, a doc for the system prompt (one per variant: `agent.py`
  for "a", `system_prompts/b_tools.md` for "b"), and maybe an alias.
  Keep all three in step, and advertise only tools the job may use.
- **Prompts are code.** Don't edit one to work around a runtime bug. Fix the runtime,
  or add a variant and compare them.
- **Database**: a schema change needs a version bump, a migration, and a test that
  opens a database from the previous version.
- **Tests** use a fake backend and a fake `podctl` script. Nothing here may reach RunPod.

# tools

The tools an agent can call, such as `write_file`, `exec` or `spawn_cpu_job`.

`dispatch.py` gets a tool name and arguments from the turn loop. It resolves aliases, checks that
the job may use the tool, looks the tool up in `registry.py` and runs it. Every tool is a function
`tool(ctx, args)` that returns a dict for the model. `ctx` is a `ToolContext` with the store, the
job, the sandbox and so on. A returned `{"error": "..."}` or any exception goes back to the agent
as an error, and the run continues.

| File | What it does |
|---|---|
| `registry.py` | All tools: name, function, limits, and the text for system prompt "a" |
| `dispatch.py` | Runs one call, if the job's `allowed_tools` permit it |
| `context.py` | `ToolContext` and `StageContext`, what a tool gets to work with |
| `aliases.py` | Short names: `cpu_job`, `ml_job` |
| `files.py` | `write_file`, `read_file` |
| `shell.py` | `exec` |
| `images.py` | `read_image`, `evict_image` |
| `crop.py` | `crop`: pieces of the original scan |
| `toolkit.py` | `validate`, `make_view`, and how every toolkit script is run |
| `review.py` | `find_uncertain`, and the check of a promotion log for `validate` |
| `reports.py` | `report_status`, `send_message` |
| `jobs.py` | `spawn_cpu_job`, `spawn_ml_job`, `job_status`, and collecting a child agent's files |
| `traces.py` | `read_trace`: what another agent did |

## Adding a tool

1. Write the function in the file it belongs to.
2. Add a `Tool` to `registry.py`, with its limits bound by `partial`.
3. Add a `## <name>` section to `../system_prompts/b_tools.md`. A test compares the two lists.

## Rules

- Only `exec` runs inside the sandbox. All other tools run on the host with the daemon's rights,
  so they must check everything the agent chose.
- Resolve every path with `resolve_guest` before using it. It refuses anything outside the
  workspace, also through a symlink.
- Toolkit scripts open files by themselves, so `run_script` first refuses a workspace with a
  symlink that leads outside. Start scripts only through it.
- A child agent never gets a tool, a budget or a spec field that its parent may not give.
- Agents and prompts depend on the result keys and error texts. Treat them as an interface.

The security tests are `test_agent_paths.py`, `test_agent_spawn_security.py` and
`test_workspace_links.py` in `orchestrator/tests/`.

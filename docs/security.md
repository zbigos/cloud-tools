# Security model

Who is trusted: the operator, the host, and the job specs the operator or the
cookbook driver writes. Who is not: the model, everything an agent sends, and
everything a pod prints or returns.

## What the sandbox protects

An agent's `exec` commands run in a bubblewrap jail (`orchestrator/sandbox.py`):

- **No network.** The jail has its own empty network namespace.
- **No host writes.** Only the agent's own `workspace/` is writable. `/usr` and
  `/etc` are mounted read-only and `/tmp` is private.
- **No leftover processes.** When a command returns, everything it started is killed.

## What runs on the host

These act on agent input outside the jail, so they are where a mistake is an escape:

| what | guard |
|---|---|
| file, image and trace tools | `paths.resolve_inside`: relative paths only, symlinks resolved, result inside the workspace |
| `crop`, `validate`, `make_view` scripts | same, plus plain names for crops, and a refusal if the workspace has a symlink leading out |
| copying a child's files to its parent | `paths.safe_copy_tree`: regular files only, never through a symlink on either side |
| `spawn_ml_job` | the agent may set only the prompt, model, system prompt, turn and attachment limits, and tools; a child never gets more tools than its parent |
| `spawn_cpu_job` | `upload` is copied to `outgoing/<job>/` at spawn; downloads land in `incoming/<job>/` and are copied into the workspace when the job ends |

`outgoing/` and `incoming/` sit next to `workspace/`, where the jail cannot see
them. The agent keeps running after a spawn, so a path that was checked at spawn
could be a symlink by the time `podctl` uses it. They are deleted when the job
ends. If results cannot be copied back, the job fails and says why.

New host-side code that touches a workspace must go through `orchestrator/paths.py`.

## What an agent can still do

- **Start CPU pods**, if it has `spawn_cpu_job`. Pods cost money, have full
  network access, and receive whatever the agent uploads. That is a way out for
  anything the agent can read. Leave the tool out of `allowed_tools` if that matters.
- **Read `/etc` and `/usr`** inside the jail. Keep secrets out of world-readable
  files there.
- **Read other agents' traces** with `read_trace`, if it has that tool.
- **Use up the machine.** There are no memory, process or disk limits yet.
- **Mislead people and other agents** through messages, status reports and files.

## The web UI

The UI has no login. Anyone who can reach it can start pods and read every job,
so **keep it on localhost** (the default) and use an SSH tunnel for remote access.

To keep web pages in your browser from using it (`orchestrator/web_guard.py`):

- the `Host` header must be `localhost`, `127.0.0.1`, `[::1]` or the `--host`
  value, with any port. This stops DNS rebinding.
- a POST is refused if its `Origin` differs from `Host`, or if the browser marks
  it as cross-site. This stops forged form posts.
- requests without an `Origin`, such as `curl`, are allowed.

These checks are not a login: they do nothing against someone who can connect
directly. With `--host 0.0.0.0`, requests by the machine's address or name are
refused. Pass that address or name as `--host` instead.

Chat subscribers added in the UI can only write inside `chat/` next to the
database. Subscribers stored before this rule keep their target.

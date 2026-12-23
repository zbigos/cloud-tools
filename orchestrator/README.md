# orchestrator

Job queue, scheduler and agent runtime for CPU and ML-agent jobs, on one
SQLite file. CPU jobs run through the `podctl` command; ML jobs run an agent
against a chat endpoint, inside a local sandbox.

Stdlib only (Python ≥ 3.11). It never imports `podctl`, only runs it.

## Schema

`orchestrator/schema.py` holds the shared enums, the `JobSpec` ABC, and the
`Job` record; the concrete specs live in their own modules.

- **`CPUJobSpec`** (`cpu.py`) — one command on one fresh instance (`shape`,
  `image`, `command`). `setup_commands` run first, in order; if any fails
  the job fails and its logs are fetched back to the host. `upload` copies
  a local dir in first; `downloads` are fetched after the runtime finishes.
  Runtime logs live at `log_remote` on the instance until collection.
- **`MLJobSpec`** (`ml.py`) — just the agent spec: a prompt for an ML
  model: `prompt`, `system_prompt`, `model` (e.g. `glimmer-1.5-1.8Mctx`),
  `allowed_tools` (e.g. `("cpu_job",)`) to spawn CPU jobs, `inputs`
  (artifact ids), turn limits, an initial `context`, and `budget_usd` for the
  CPU pods it starts (see [Money](#money)). The model pod has no cap here:
  several jobs may share it, and its lifetime is a property of the `Pod`.
- **`Job`** — the stored record: `id`, `kind`, `status`, `owner_id`,
  `parent_job_id`, `pod_key` (ML jobs only, orchestrator-assigned),
  `progress_pct`, attached `instance_id`/`provider`/`shape` (CPU jobs are
  1:1; ML jobs see theirs via their pod), `error`, `exit_code`,
  timestamps. Lifecycle is enforced in `ALLOWED_TRANSITIONS`:
  `queued → provisioning → setup → running → collecting → destroying → succeeded`,
  with `failed`/`cancelled` exits. ML jobs may go `running → succeeded`
  directly. Terminal jobs lock `progress_pct`.
- **`Pod` / `PodSpec`** (`pods.py`) — a serving pod for one model, serving
  several ML jobs at once. The orchestrator names pods itself —
  `"<model>:<n>"` — based on load: `find_pod_for()` reuses the oldest live
  pod with a free slot (up to `max_jobs`), and the next pod is created only
  when all are full. `assign_pod()` attaches a job (model must match).
- **`LifetimeMode`** — on `CPUJobSpec` (the job owns its instance) and on
  `PodSpec` (the pod outlives individual jobs): `TERMINATE_WHEN_DONE`
  (default: destroy after collection / when the last job finishes; CPU pods
  also get a deadline as a backstop, see [Money](#money)),
  `TERMINATE_TIME_BOUND` (destroy at `lifetime_bound_s` after provisioning;
  bound required), or `NO_TERMINATE` (never auto-destroy; no bound allowed;
  only for the operator, agents can't use it).
- **`MLContext`** — conversation `messages`, a `summary`, free-form
  `state`, and a `version`. This is the resume unit (see below).

## Database

The schema is an ordered list of migrations in `orchestrator/db_schema.py`,
applied when a database is opened. A database from a newer version is refused.
`orchestrator/store.py` — SQLite, one file, tables:

| table | holds |
|---|---|
| `jobs` | one row per job; spec as JSON, status, progress, instance, `pod_key`, ownership |
| `pods` | one row per serving pod; model, shape, lifetime, status, instance |
| `artifacts` | inputs, outputs, and logs (host `path` and/or instance `remote_path`) |
| `ml_contexts` | current resumable context per ML job (1:1 with ML jobs) |
| `cpu_runs` | the ledger: what each CPU job's pod costs, and until when it can (`ledger.py`) |
| `meta` | schema version and settings |

Default location is **outside the repo**: `$ORCHESTRATOR_DB`, else
`$XDG_DATA_HOME/orchestrator/jobs.db`, else
`~/.local/share/orchestrator/jobs.db`. `*.db` / `*.sqlite*` are
git-ignored, so a database file can never be committed by accident.

## Ownership and resume

`owner_id` is the ultimate principal; `parent_job_id` is the immediate
spawner. An ML job spawning CPU jobs records them with
`parent_job_id=<ml job id>` and the ML job's `owner_id`. `children()` and
`lineage()` walk the tree; `list_jobs(owner_id=...)` filters by principal.

ML context is seeded from the spec at creation (version 1) and then lives
in `ml_contexts`: `append_message()` / `set_ml_context()` bump `version`,
and `get_ml_context()` always returns the latest — a resumed run fetches
that, not the original prompt definition.

## Example

```python
from orchestrator import CPUJobSpec, JobStatus, JobStore, MLJobSpec, MLContext, ChatMessage

store = JobStore()  # default path above

agent = store.create_job(
    MLJobSpec(prompt="Fix the failing tests.", model="glimmer-1.5-1.8Mctx",
              allowed_tools=("cpu_job",)),
    owner_id="user:zbign",
)
worker = store.create_job(
    CPUJobSpec(shape="cpu3c-8", image="python:3.12-slim", command="pytest -q",
               setup_commands=("pip install -e .",)),
    owner_id="user:zbign", parent_job_id=agent.id,
)
store.update_status(worker.id, JobStatus.PROVISIONING)
store.attach_instance(worker.id, "inst-123", provider="runpod", shape="cpu3c-8")
store.append_message(agent.id, ChatMessage(role="assistant", content="Spawning a CPU job."))
print(store.get_ml_context(agent.id).version)  # 2
```

## Daemon

`orchestrator` (or `python -m orchestrator`) runs a stdlib-only daemon:
a scheduler thread plus a server-rendered HTML interface on
`http://127.0.0.1:8080` (flags: `--db`, `--host`, `--port`, `--tick`,
`--owner`, `--podctl`, `--no-discovery`, `--cpu-executor`). No framework; the dashboard reloads itself with a few lines of JavaScript.

- **Pods (external)** — pods already running via podctl, discovered
  read-only (`podctl --json ls` + serve state), with provider-reported rates.
  They count in the burn rate. If `ls` fails the page says so and keeps
  showing the last known list.
- **Pods** — orchestrator-managed pods: model, shape, status, lifetime, live/total jobs, instance,
  age, $/hr and cost-so-far (from `catalog.py`'s shape rates, scaled by
  the `:N` GPU count; unknown shapes show no cost), plus a Terminate button.
  For a pod on a real instance that runs `podctl destroy`; if it fails, the pod
  stays listed and you see the error.
- **Pending / Active / Recently finished** — queued, in-flight (with
  progress), and terminal jobs, with Cancel buttons.
- **Controls** — Start/Stop the scheduler and Allow/Disallow automatic
  pod creation (both persisted in `meta`). With auto-creation allowed,
  queued ML jobs get pods automatically, reusing a pod with a free slot
  first; with it disallowed, queue specs first (e.g. from the chat agent
  on a long-lived `NO_TERMINATE` pod) and then **Kick off a pod** by hand
  (model, shape, lifetime, capacity) to assign all pending jobs for that
  model to it.
- **Access** — there is no login, so keep the daemon on localhost. Requests
  must name this server in `Host` (`localhost`, `127.0.0.1`, `[::1]` or the
  `--host` value), and form posts from other sites are refused. See
  [docs/security.md](../docs/security.md).
- **Queue a new ML/CPU job** forms; `GET /api/state` returns the same view
  as JSON.
- **`/notifications`** — a separate page: **Pending** notifications
  (recorded but not fully delivered, with a Retry button) and **Sent**,
  plus notification settings. `GET /api/notifications` returns them as JSON.

## CPU jobs

With `--cpu-executor`, a queued CPU job becomes a detached `podctl run`
process. The daemon doesn't own it, it follows it, through
`runs/<job id>/` next to the database (private to your user):

| file | |
|---|---|
| `launch.json` | the command and pod name, written before the process starts |
| `events.jsonl` | written by podctl (`--events`): the only source of pod ids, phases and results |
| `output.log` | podctl's and the job's output. Only `PROGRESS <0-100>` lines are read from it |
| `lock` | locked by podctl for as long as it lives |

At most `launch_batch` pods start per tick and `max_cpu_pods` exist at once. If
there is no capacity (or RunPod answers 429 or 5xx) the job goes back to the
queue and all launches pause, 30 s at first and up to 5 min; after 6 attempts
the job fails. Cancelling asks podctl to destroy the pod. If that didn't happen
within 30 s, the daemon destroys it.

While the scheduler is stopped nothing new starts, but running CPU jobs are
still followed, cancelled and kept inside their budget.

## Money

**An agent has a budget for the CPU pods it starts**: `MLJobSpec.budget_usd`, or
`default_agent_budget_usd` ($5). The topmost agent holds it, and all its
descendants spend from it. The pod the model runs on is not included, and
neither is storage. Agents can't change it.

The money is shared as time. Every running pod is entitled to the same time:
$10 and two $1/hr pods means 5 hours each. When one finishes early the other
gets its time; when the agent adds an expensive pod, everyone gets less.

What is guaranteed, at any moment and even if the scheduler dies:

> spent so far + (rate × time until the deadline the provider holds), summed
> over the pods, is at most the budget.

To keep provider calls rare, entitlements are only computed locally
(`deadlines.py`). Pods queued together get deadlines that already count each
other. A later deadline is sent when a pod gets close to its current one (15
minutes, or a quarter of its last extension). An earlier one is sent, and
confirmed, before a new pod that needs the money is created. Consequences:

- if the scheduler stays down, pods stop at the last deadline sent, which can be
  earlier than what the budget would have allowed;
- the real price is only known once a pod exists. If it is higher than quoted,
  deadlines are shortened right away;
- a job that would leave some pod less than `min_pod_minutes` waits for its
  siblings, or fails with "budget exhausted" if there are none. Its shape must
  have a known price.

**CPU jobs you queue yourself have no budget.** Their pod is stopped after 30
minutes, unless the spec has `lifetime: terminate_time_bound` with a
`lifetime_bound_s`. A pod is billed until it is confirmed gone: a failed destroy
stays in the ledger, keeps counting, and is retried every 30 s.

```bash
cloudctl show <job id>          # includes the budget, spend and stop time
cloudctl budget <agent id> 20   # raise it, also while the agent runs
cloudctl settings               # all settings; `settings <key> <value>` changes one
```

If something looks wrong, see [docs/runbook.md](../docs/runbook.md).

## Restarting

The daemon can be stopped, killed or upgraded at any moment. CPU jobs run in their own
processes and go on without it; agents continue from their last saved turn.

```bash
cloudctl restart       # after an update: loads the new code, reports what it picked up again
```

That sends SIGHUP. The daemon checks that the new code can be imported (if not, it logs why
and stays), then replaces itself, keeping its pid. SIGTERM and Ctrl-C exit at once. Closing
the terminal it runs in is also a SIGHUP, so that restarts it rather than ending it.

On start it settles, follows again, cleans up after or queues again every CPU job that was
going; [the runbook](../docs/runbook.md#restarting-the-daemon) has the details.

An agent that was in the middle of a tool call is told that the call was interrupted and
that it should check before repeating it. `max_turns` keeps counting across restarts; only
`cloudctl resume` starts the count again.

Only one daemon can use a database; a second one exits with a message. The dashboard shows
NOT RESPONDING if the scheduler hasn't ticked for a minute, and the last error it hit.

Under systemd the unit needs `KillMode=process`, see the runbook for an example.

## Notifications

`orchestrator/notifications.py`: the scheduler and job creation emit
`Event`s (`job_queued`, `job_status`, `job_progress`, `pod_created`,
`pod_provisioned`, `pod_terminated`). Every event is recorded in the
`notifications` table (schema v3), then fanned out by the `Router` to
matching `Subscriber`s. Delivery is best-effort — a dead subscriber never
breaks the scheduler; failed deliveries leave the notification `pending`
(or `partial`) for retry.

Subscribers are settings, persisted as JSON in `meta`:

| channel | target | meaning |
|---|---|---|
| `webhook` | URL | HTTP POST of the notification JSON |
| `chat` | file name, e.g. `ops.jsonl` | append one JSON line per notification to that file in `chat/` next to the database — a chat session polls it |
| `log` | — | print to stdout |

Each subscriber filters by event and job kind (empty = all) and throttles
progress events to crossings of its `min_progress_pct` step (default 10%).
There is no push channel into a Claude Code session itself; `chat`
subscribers write to a pollable JSONL file. Agent status reports and
messages arrive as `agent_status` / `agent_message` events (see below).

Provisioning goes through a `PodBackend`; the default `DryRunBackend`
hands out synthetic `dryrun-…` instance ids and creates nothing real. A
RunPod backend (provisioning via podctl) is the next step, with the runner.
This is about serving pods only; CPU jobs get real pods with `--cpu-executor`.

## ML-agent runtime

`orchestrator/agent.py` runs ML jobs. The scheduler advances a queued ML
job to `running` once its pod is up; if the daemon has an agent runtime,
a worker thread drives it. The runtime loops over a chat backend and
dispatches the single JSON action the model emits each turn:
`{"tool": "<name>", "args": {...}}` or `{"final": "..."}`. Every turn is
persisted to the job's versioned ML context, so a run can resume from its
last persisted message.

**Sandbox** (`orchestrator/sandbox.py`): the agent's only writable place
is its workspace (`--agents-dir/<job_id>/workspace`, bind-mounted at
`/workspace`); the rest of the filesystem is read-only and there is **no
network** — bubblewrap user/mount/pid/net namespaces. A hypervisor
backend can implement the same `Sandbox` protocol later. `bwrap` must be
on PATH.

**Tools**: `write_file`, `read_file`, `exec` (in the sandbox, with
timeout), `report_status` (status reports for the UI + `agent_status`
notifications, optional `progress_pct`), `send_message` (to the operator,
`agent_message`), `spawn_cpu_job` (a validated `CPUJobSpec` JSON, created
as a child job of the ML job), and `job_status` (poll one of its children).
Both return the budget (total, spent, remaining) and when the pod stops.
`MLJobSpec.allowed_tools` restricts which tools a job may use (`cpu_job` and
`ml_job` are short for the spawn tools). A child agent gets its parent's
tools, or a subset. An agent may set only `prompt`, `model`, `system_prompt`,
`max_turns`, `max_trajectory_attachments` and `allowed_tools` on a child.

**Files of spawned CPU jobs**: `upload` and `downloads[].local` are relative
to the agent's workspace; absolute paths, `..` and symlinks are refused or
left out. The upload is copied at spawn and results are copied into the
workspace just before the job finishes, through `outgoing/` and `incoming/`
next to it. A job whose results cannot be placed, or are missing, fails.
[docs/security.md](../docs/security.md) explains why.

**Backends**: `HttpChatBackend` talks OpenAI-compatible chat completions
(enable with `--agent-http http://127.0.0.1:8088`, e.g. from
`podctl model tunnel <pod> --local-port 8088`); `ScriptedBackend` replays
canned replies for tests and the local demo in
`experiments/raytracer/agent_demo.py` (real bwrap, no pods, no spend).

The dashboard's **Agents** table shows each ML job's turn count and its
latest status report. Provisioning is still `DryRunBackend`: the model
endpoint comes from the tunnel, not from an orchestrator-provisioned pod.

## Cookbook transcription pipeline

`orchestrator/cookbook/` ports the handoff bundle (prep → transcription
ML job → resolve ML job → validator ML job → build, plus trace-review
jobs) onto ML jobs with structured tools only: `read_image`, `crop`,
`validate`, `make_view`, `read_file`, `write_file`, `read_trace` — no
shell access. The driver creates jobs; the scheduler + `AgentRuntime`
drive them. Stage info travels in `MLJobSpec.context.state["cookbook"]`
so the `prepare` hook (wired in `cli.py`) stages prep outputs and
inputs into each job's workspace.

```bash
# daemon, with the agent runtime and cookbook staging:
python -m orchestrator --agent-http http://127.0.0.1:8000

# synthetic test page (small, printed Polish recipe), then run it:
python -m orchestrator.cookbook synth /tmp/synth.png --variant 1
python -m orchestrator.cookbook run /tmp/synth.png --parallel 2 \
    --venv-python <python with cv2/scipy>
```

`run_pages` caps concurrency at 3 ML jobs (the serving pod's slots
usually bind first), and the scheduler enforces a global in-flight cap
of 1 ML agent job by default (`cloudctl settings max_in_flight_ml N`)
so UI-queued jobs obey the same GPU limit. An agent with a live child agent
doesn't count, or the child could never start. `read_trace` reads another
ML job's trace from the database only (persisted ML context);
trace-review jobs use it to report where a previous agent got
confused.

Runtime-enforced guards (not prompt pleas): repeated-phrase loop
detection discards looping replies before dispatch, identical-call
streaks are refused, `validate` requires a read-back of the file after
the last write, and image attachments are capped per request via
`MLJobSpec.max_trajectory_attachments` (the agent-managed image pool,
default 10) -- the cap that keeps request bodies under the server's
size limit on long runs.

## Tests

```bash
make test                                 # from the repo root: both packages, in parallel
python -m pytest orchestrator/tests       # just this one, serially
```

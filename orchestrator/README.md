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
  (artifact ids), turn budgets, `prompt_variant` (which built-in system
  prompt, default `"a"`), and an initial `context`. No cost cap, no
  lifetime, no pod key — several jobs may share one serving pod, and pod
  assignment and termination are properties of the `Pod`, not the job.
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
  (default: destroy after collection / when the last job finishes),
  `TERMINATE_TIME_BOUND` (destroy at `lifetime_bound_s` after provisioning;
  bound required), or `NO_TERMINATE` (never auto-destroy; no bound allowed).
- **`MLContext`** — conversation `messages`, a `summary`, free-form
  `state`, and a `version`. This is the resume unit (see below).

## Database

DDL lives in `orchestrator/db_schema.py` (`SCHEMA_VERSION` + `init_db`);
`orchestrator/store.py` — SQLite, one file, tables:

| table | holds |
|---|---|
| `jobs` | one row per job; spec as JSON, status, progress, instance, `pod_key`, ownership |
| `pods` | one row per serving pod; model, shape, lifetime, status, instance |
| `artifacts` | inputs, outputs, and logs (host `path` and/or instance `remote_path`) |
| `ml_contexts` | current resumable context per ML job (1:1 with ML jobs) |
| `meta` | schema version |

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
`--owner`, `--podctl`, `--no-discovery`). No framework; the dashboard reloads itself with a few lines of JavaScript.

- **Pods (external)** — pods already running via podctl, discovered
  read-only (`podctl --json ls` + serve state), with provider-reported rates.
- **Pods** — orchestrator-managed pods: model, shape, status, lifetime, live/total jobs, instance,
  age, $/hr and cost-so-far (from `catalog.py`'s shape rates, scaled by
  the `:N` GPU count; unknown shapes show no cost), plus a Terminate button.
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
backend can implement the same `Sandbox` protocol later. `bwrap` and
`prlimit` (util-linux) must be on PATH. A command gets 4 GB of memory per
process, 512 processes and 2 GB per file; change that with
`--sandbox-memory-gb`, `--sandbox-processes` and `--sandbox-file-gb`. Programs
that reserve a lot of address space, such as Java or Node, may need more.

`--agents-dir` defaults to `$XDG_DATA_HOME/orchestrator/agents`, else
`~/.local/share/orchestrator/agents`. If only the second one exists, it stays in
use. The cookbook driver uses the same rule.

**Replies**: a reply must hold one action. If it holds several different ones,
nothing is run and the agent is asked for exactly one. In a reply with
chat-template headers the last action outside the reasoning (`to=self`) counts.

**Tools**: `write_file`, `read_file`, `exec` (in the sandbox, with
timeout), `report_status` (status reports for the UI + `agent_status`
notifications, optional `progress_pct`), `send_message` (to the operator,
`agent_message`), `spawn_cpu_job` (a validated `CPUJobSpec` JSON, created
as a child job of the ML job), and `job_status` (poll one of its children).
`MLJobSpec.allowed_tools` restricts which tools a job may use (`cpu_job` and
`ml_job` are short for the spawn tools). A child agent gets its parent's
tools, or a subset. An agent may set only `prompt`, `model`, `system_prompt`,
`max_turns`, `max_trajectory_attachments` and `allowed_tools` on a child.

**Files of spawned CPU jobs**: `upload` and `downloads[].local` are relative
to the agent's workspace (`/workspace/...` works too); other absolute paths,
`..` and symlinks are refused or left out. The upload is copied at spawn and results are copied into the
workspace just before the job finishes, through `outgoing/` and `incoming/`
next to it. A job whose results cannot be placed, or are missing, fails.
[docs/security.md](../docs/security.md) explains why.

**Backends**: `HttpChatBackend` talks OpenAI-compatible chat completions
(enable with `--agent-http http://127.0.0.1:8088`, e.g. from
`podctl model tunnel <pod> --local-port 8088`); `ScriptedBackend` replays
canned replies for tests and the local demo in
`experiments/raytracer/agent_demo.py` (real bwrap, no pods, no spend).
No sampling temperature is sent, so the server's preset for the model applies.
`--agent-temperature 0.2` overrides it for all agents.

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

`run` picks up where it left off: a stage job that is running or finished is
reused if the scan's content, prompt, model, variant and inputs are all the same.
`--fresh` starts over. Outputs are named after the scan's file name, so give
books that share page names their own `--transcripts-dir`, `--work-root`,
`--pages-dir` and `--reviews-dir`.

`run_pages` caps concurrency at 3 ML jobs (the serving pod's slots
usually bind first), and the scheduler enforces a global in-flight cap
of 1 ML agent job by default (`cloudctl settings max_in_flight_ml N`)
so UI-queued jobs obey the same GPU limit. `read_trace` reads another
ML job's trace from the database only (persisted ML context);
trace-review jobs use it to report where a previous agent got
confused.

Runtime-enforced guards (not prompt pleas): repeated-phrase loop
detection discards looping replies before dispatch (it checks the text around
an action and its `final` summary, not the files an action writes), identical-call
streaks are refused (except polls of a job that is still going), `validate`
requires a read-back of the file after the last write and that the agent itself
opened every crop its promotion log cites (the validator gets the transcriber's
crops, kept in `<transcripts-dir>/<page>.evidence/`), and image attachments are capped per request via
`MLJobSpec.max_trajectory_attachments` (the agent-managed image pool,
default 10) -- the cap that keeps request bodies under the server's
size limit on long runs.

### Comparing prompts (A/B)

Prompt set `a` is the original and the default. Set `b` is a tighter rewrite:
stage prompts in `cookbook/prompts/b/`, system prompt in `system_prompts/`.
`--prompts` switches both. Everything `b` writes goes to a `b/` subfolder.
Restart the daemon after updating, since it is what renders the system prompt.

```bash
# A page with known text. This also writes /tmp/synth.truth.json.
python -m orchestrator.cookbook synth /tmp/synth.png --variant 1
python -m orchestrator.cookbook run /tmp/synth.png --prompts a --skip-build
python -m orchestrator.cookbook run /tmp/synth.png --prompts b --skip-build

# JOB_A and JOB_B: the synth-transcribe ids that `run` printed.
python -m orchestrator.cookbook compare \
    transcripts/synth.json transcripts/b/synth.json \
    --truth /tmp/synth.truth.json --jobs JOB_A JOB_B
```

`synth.json` is the transcription stage alone and `synth-final.json` the whole
pipeline. For a real page, leave out `--truth`, or write the correct text
yourself in the same JSON format and pass that.

How to read the result:

- **Look at "certain and correct" first.** Most certain words are never checked
  again, so a wrong one stays in the book.
- **Agreement is not accuracy.** Without `--truth` the report only shows where the
  runs differ. You have to look at the scan to see which one is right, and words
  that both misread do not show up at all.
- **One page does not pick a winner.** The same prompt gives different results from
  run to run. Use several real pages, and repeat a run with `--fresh` and another
  `--transcripts-dir` to see how much it varies by itself. The synthetic page is
  printed text, so it tests the pipeline more than the reading.

The experiments take the same switch, and `compare` works on jobs alone:

```bash
python experiments/comic/submit_agent.py --prompts b
python experiments/raytracer/submit_agent.py --prompts b    # rents 16 machines
python -m orchestrator.cookbook compare --jobs JOB_A JOB_B
```

## Tests

```bash
make test                                 # from the repo root: both packages, in parallel
python -m pytest orchestrator/tests       # just this one, serially
```

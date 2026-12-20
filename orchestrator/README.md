# orchestrator

Job schema and state store for CPU and ML-agent jobs. **This stage is
schema + database only** — there is no runner yet. The runner (provision →
setup → runtime → collect → destroy, and the ML-agent loop) will sit on
top of `JobStore`.

Stdlib only (Python ≥ 3.11): dataclasses + `sqlite3`. No dependency on
`podctl`; the two meet later, when the runner creates instances.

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
  (artifact ids), turn budgets, and an initial `context`. No cost cap, no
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

## Tests

```bash
python -m pytest orchestrator/tests -q   # needs pytest; no install required (conftest adds src/)
```

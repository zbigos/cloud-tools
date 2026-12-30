# orchestrator

A daemon that queues and runs two kinds of jobs, with a web UI:

- a **CPU job** is one command on a fresh cloud pod, run through the `podctl` command;
- an **ML job** is an agent: a model you serve, working on a task in a local sandbox. It can start
  CPU jobs and other agents.

Everything is kept in one SQLite file. It needs Python 3.11 or newer and nothing else; it never
imports `podctl`, only runs it.

This page is for using it. How the code works starts at
[`src/orchestrator/README.md`](src/orchestrator/README.md).

## Install and start

```bash
make install          # in the repo root, once: podctl, orchestrator and cloudctl
orchestrator --cpu-executor --agent-http http://127.0.0.1:8088
```

Then open http://127.0.0.1:8080, start the scheduler and allow automatic pod creation. Both are
off in a new database, and are remembered from then on.

| Option | Meaning |
|---|---|
| `--cpu-executor` | Run CPU jobs on real pods. Without it they stay queued |
| `--agent-http URL` | The model's chat endpoint, for example from `podctl model tunnel <pod> --local-port 8088`. Without it agents don't run |
| `--db PATH` | The database. Default: `$ORCHESTRATOR_DB`, else `$XDG_DATA_HOME/orchestrator/jobs.db`, else `~/.local/share/orchestrator/jobs.db` |
| `--host`, `--port`, `--tick` | Default `127.0.0.1`, `8080` and 5 seconds |
| `--podctl PATH`, `--no-discovery` | Which `podctl` to run; don't show other pods or use them for agents |
| `--base-dir DIR` | Where relative upload and download paths of CPU jobs start. Default: the current directory |
| `--agents-dir DIR` | Where agents keep their files. Default: `orchestrator/agents` under `$XDG_DATA_HOME` or `~/.local/share` |
| `--agent-temperature T` | Default: not sent, so the server's own setting applies |
| `--sandbox-memory-gb`, `--sandbox-processes`, `--sandbox-file-gb` | Limits of a command an agent runs: 4 GB per process, 512 processes, 2 GB per file; 0 for no limit. Java and Node may need more memory |

Agents need `bwrap` (bubblewrap) and `prlimit` (util-linux) on the PATH.

## The web UI

- **Pods**: serving pods and everything else `podctl` sees, with age, price and burn rate. If
  `podctl ls` fails, the page says so and keeps showing the last list.
- **Pending, Active, Recently finished, Agents**: the jobs. An agent's page shows its
  conversation, its reasoning, its child jobs and its budget. Jobs that finished more than 24 hours
  ago are on `/archive`.
- **Forms**: queue a job, cancel one, kick off a serving pod, terminate a pod.
- The pages update by themselves when something changes, without reloading.
- `/notifications`: what was sent to whom, and who gets what (see [below](#notifications)).
- `/api/state`, `/api/job/<id>` and `/api/notifications` return the same as JSON.

There is no login, so keep the daemon on localhost. Requests must name this server in `Host`, and
form posts from other sites are refused. See [docs/security.md](../docs/security.md).

**Serving pods**: an agent waits until a pod serves its model. The daemon uses a pod it finds
through `podctl ls`. It doesn't create serving pods yet, so start the model with
`podctl`. *Kick off a pod* only adds a record with a made-up instance: it lets agents run against
`--agent-http` when the daemon can't see the real pod.

## cloudctl

`cloudctl` does from the terminal what the UI does, and more. It works on the database, so give it
the same `--db`. `cloudctl <command> --help` has the options.

| Command | |
|---|---|
| `jobs`, `show ID`, `wait ID` | list jobs, look at one, wait until it is over |
| `trace ID` | what an agent thought and did, turn by turn |
| `resume ID` | queue a finished or failed job again. An agent goes on from its last turn |
| `budget ID [DOLLARS]` | show or change an agent's budget, also while it runs |
| `settings [KEY VALUE]` | show or change the daemon's settings |
| `scheduler start\|stop\|status` | the switch from the UI |
| `state` | job counts and settings |
| `restart` | restart the daemon with the code now on disk |
| `archive`, `unarchive` | hide jobs from the dashboard. Lists only, unless you add `--yes` |

## Queue jobs from Python

The forms only have the basic fields. A script can set all of them, on the daemon's database:

```python
from orchestrator import CPUJobSpec, DownloadSpec, JobStore, MLJobSpec

store = JobStore()  # the default database
store.create_job(CPUJobSpec(shape="cpu3c-8", image="python:3.12-slim", command="pytest -q",
                            setup_commands=("pip install -e .",), upload="/home/me/project",
                            downloads=(DownloadSpec("report.xml", "/home/me/report.xml"),)),
                 owner_id="user:me")
store.create_job(MLJobSpec(prompt="Fix the failing tests.", model="glimmer-1.5-1.8Mctx",
                           allowed_tools=("write_file", "read_file", "exec", "cpu_job"), budget_usd=10),
                 owner_id="user:me")
```

[`cpu.py`](src/orchestrator/cpu.py) and [`ml.py`](src/orchestrator/ml.py) describe every field.

## CPU jobs

At most `launch_batch` pods start per tick and `max_cpu_pods` exist at once. If there is no
capacity (or RunPod answers 429 or 5xx) the job goes back to the queue and all launches pause, 30 s
at first and up to 5 min; after 6 attempts the job fails. Cancelling asks podctl to destroy the
pod. If that didn't happen within 30 s, the daemon destroys it.

**A job waits while it doesn't fit into your RunPod account.** `max_vcpus` (64) covers all CPU pods
together, `max_gpus` (8) all GPUs. The vCPUs of GPU pods don't count, as at RunPod. Pods that you or
another program started do count, unless the daemon runs with `--no-discovery`. Older jobs go first:
if a big one waits, smaller ones that need the same thing wait behind it. A job that needs more than
the whole limit fails. After a change of your [usage tier](https://docs.runpod.io/accounts-billing/usage-tiers):
`cloudctl settings max_vcpus 256`.

While the scheduler is stopped nothing new starts, but running CPU jobs are still followed,
cancelled and kept inside their budget. A job that prints lines like `PROGRESS 40` gets a progress
bar. Its log and podctl's are in `runs/<job id>/output.log` next to the database.

## Money

**An agent has a budget for the CPU pods it starts**: `MLJobSpec.budget_usd`, or
`default_agent_budget_usd` ($5). The topmost agent holds it, and all its descendants spend from it.
The pod the model runs on is not included, and neither is storage. Agents can't change it.

The money is shared as time. Every running pod is entitled to the same time: $10 and two $1/hr pods
means 5 hours each. When one finishes early the other gets its time; when the agent adds an
expensive pod, everyone gets less.

What is guaranteed, at any moment and even if the scheduler dies:

> spent so far + (rate × time until the deadline the provider holds), summed over the pods, is at
> most the budget.

What that means in practice:

- if the scheduler stays down, pods stop at the last deadline sent, which can be earlier than what
  the budget would have allowed;
- the real price is only known once a pod exists. If it is higher than quoted, deadlines are
  shortened right away;
- a job that would leave some pod less than `min_pod_minutes` waits for its siblings, or fails with
  "budget exhausted" if there are none. Its shape must have a known price.

**CPU jobs you queue yourself have no budget.** Their pod is stopped after 30 minutes, unless the
spec has `lifetime: terminate_time_bound` with a `lifetime_bound_s`. A pod is billed until it is
confirmed gone: a failed destroy stays on record, keeps counting, and is retried every 30 s.

If something looks wrong, see [docs/runbook.md](../docs/runbook.md). How it works inside is in
[`money/`](src/orchestrator/money/README.md).

## Restarting

The daemon can be stopped, killed or upgraded at any moment. CPU jobs run in their own processes
and go on without it; agents continue from their last saved turn.

```bash
cloudctl restart       # after an update: loads the new code, reports what it picked up again
```

That sends SIGHUP. The daemon checks that the new code can be imported (if not, it logs why and
stays), then replaces itself, keeping its pid. SIGTERM and Ctrl-C exit at once. Closing the terminal
it runs in is also a SIGHUP, so that restarts it rather than ending it.

`max_turns` keeps counting across restarts; only `cloudctl resume` starts the count again. Only one
daemon can use a database; a second one exits with a message. The dashboard shows NOT RESPONDING if
the scheduler hasn't ticked for a minute, and the last error it hit.

What happens to each running job, and how to set it up under systemd (it needs
`KillMode=process`): [the runbook](../docs/runbook.md#restarting-the-daemon).

## Notifications

Every event is recorded: a job was queued, changed status or made progress, a pod came or went, an
agent reported or sent a message. Subscribers, set up on `/notifications`, are told about them:

| Channel | Target | |
|---|---|---|
| `webhook` | a URL | gets the event as JSON, by POST |
| `chat` | a file name, e.g. `ops.jsonl` | one JSON line per event, in `chat/` next to the database |
| `log` | | printed by the daemon |

Each subscriber can filter by event and job kind, and gets progress only in steps (10% by default).
Delivery is tried once. What failed stays under Pending, with a Retry button.

## Cookbook

[`cookbook/`](src/orchestrator/cookbook/README.md) turns scanned recipe pages into checked
transcriptions with a chain of agent jobs, and compares prompt sets.

## Tests

```bash
make test                                 # from the repo root: both packages, in parallel
python -m pytest orchestrator/tests       # just this one
```

See [`tests/README.md`](tests/README.md).

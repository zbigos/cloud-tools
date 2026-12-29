# orchestrator (the package)

The daemon and its command line tools. [The user guide](../../README.md) says how to use them.

## The parts

| Folder | What it does |
|---|---|
| [`store/`](store/README.md) | The SQLite database. Everything else reads and writes through it |
| [`cpu_jobs/`](cpu_jobs/README.md) | Runs CPU jobs through `podctl` and cleans up their pods |
| [`money/`](money/README.md) | Keeps each agent's pods inside its budget |
| [`agent/`](agent/README.md) | Runs agents: the turn loop, the tools, the sandbox |
| [`web/`](web/README.md) | The dashboard and the JSON API |
| [`cloudctl/`](cloudctl/README.md) | The `cloudctl` command |
| [`cookbook/`](cookbook/README.md) | An application on top: a chain of agent jobs that transcribes scanned pages |

| File | What it does |
|---|---|
| `schema.py` | What a job is: kinds, statuses, which status may follow which |
| `cpu.py` | `CPUJobSpec`: one command on one fresh pod |
| `ml.py` | `MLJobSpec`: an agent's task and limits. `MLContext`: its conversation |
| `pods.py` | `Pod`: serves one model to several agents |
| `cli.py` | The `orchestrator` command: reads the options and puts the parts together |
| `daemon.py` | One process per database, and restarting it in place |
| `server.py` | `OrchestratorApp`: what an operator can do, and the checked way to change a job's status |
| `scheduler.py` | One tick: what is done in which order, serving pods, and starting agents |
| `notifications.py` | Records events and tells subscribers |
| `settings.py` | The settings an operator can change, with defaults and limits |
| `heartbeat.py` | Whether the scheduler is alive, and its last error |
| `paths.py` | Paths and copies that agents can't use to get out of their workspace |
| `data_dir.py` | Where agents keep their files by default |
| `catalog.py` | Known models, the pod shape each needs, and rough prices for display |

## How a job travels

**Submitted.** The web form, a script, an agent's `spawn_cpu_job` or `cloudctl resume` leaves a row
with status `queued`. Nothing else happens until the scheduler ticks (every 5 seconds).

**A CPU job:**

1. `cpu_jobs/dispatch.py` picks it, if limits and capacity allow. If an agent started it,
   `money/deadlines.py` says how long its pod may run, or that there is no money.
2. `cpu_jobs/follow.py` writes the start into the ledger and launches a detached `podctl run`.
3. On every tick it reads what podctl reported and moves the job along: `allocating`,
   `provisioning`, `running`, `collecting`, `destroying`. Without capacity it goes back to `queued`.
4. The results are copied to where they belong, and the job is `succeeded` or `failed`.
5. The ledger entry is closed once the pod is confirmed gone. Until then it counts as billing.

**An agent job:**

1. `scheduler.py` finds a pod that serves its model: `provisioning`, then `running`.
2. It starts a thread that calls `AgentRuntime.run`, for `max_in_flight_ml` agents at a time. An
   agent waiting for its child agent doesn't count, or the child could never start.
3. The runtime stores every turn, so a new daemon goes on where the old one stopped.

A job started by an agent has it as its parent, and the same owner. That tree decides who pays, and
whose jobs an agent may ask about.

## Before you change something

- **The daemon can die between any two lines.** Write down what you are about to do before doing
  it, and make the next tick able to finish or undo it. `test_daemon_kill.py` kills a real one.
- **Status changes go through `OrchestratorApp._transition`**, which checks them and tells
  subscribers.
- A tick must not block for long or raise: other jobs are waiting. A failing stage is logged and
  tried again on the next tick.
- Only the standard library, and no import of `podctl`.

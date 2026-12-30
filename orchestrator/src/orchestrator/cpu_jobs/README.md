# cpu_jobs

Runs CPU jobs. The daemon doesn't run them itself: it starts one detached `podctl run` per job and
follows it through files, so a job survives the daemon.

`Dispatcher` is called by the scheduler on every tick. It first follows what runs, then starts what
may start. Each job has a directory `runs/<job id>/` next to the database, private to your user:

| In a run directory | |
|---|---|
| `launch.json` | the command and pod name, written before the process starts |
| `events.jsonl` | written by podctl (`--events`): the only source of pod ids, phases and results |
| `output.log` | podctl's and the job's output. Only `PROGRESS <0-100>` lines are read from it |
| `lock` | locked by podctl for as long as it lives |

| File | What it does |
|---|---|
| `dispatch.py` | Which queued jobs start now, and waiting when there is no capacity |
| `quota.py` | Whether a job fits into the vCPU and GPU limits of the provider account |
| `follow.py` | One job from launch to result: reads the events and moves the job along |
| `cleanup.py` | Makes sure the pod is gone, before its ledger entry is closed |
| `processes.py` | Starts, stops and reaps the podctl processes |
| `run_dir.py` | The run directory: writing and reading the files above |
| `reconcile.py` | At startup: jobs that look active, but have no ledger entry |
| `executor.py` | The settings for running jobs, and the `podctl run` command line |
| `files.py` | Copies an agent's files to and from its CPU jobs |
| `podctl_client.py` | The short podctl commands: `price`, `extend`, `destroy`, `ls` |
| `pod_listing.py` | Calls `podctl ls` as rarely as possible |
| `discover.py` | Reads the answer of `podctl ls` |

## Files of an agent's jobs

`upload` and `downloads[].local` are paths in the agent's workspace. The upload is copied when the
job is created, and results are copied back just before the job ends, through `outgoing/` and
`incoming/` next to the workspace, where the agent can't touch them. A job whose results are missing
or can't be placed fails. [docs/security.md](../../../../docs/security.md) explains why.

## Before you change something

- Every step is on record before the next one: ledger, status, `launch.json`, process. The order
  is what makes a crash safe.
- "podctl failed" never means "no pod". If `podctl ls` fails, decide nothing and wait for the next
  tick.
- `output.log` is untrusted. Never read a pod id or a phase from it.
- Everything here works from the ledger and the run directories, not from memory, because an
  earlier daemon may have started the job.

Tests use a fake `podctl` ([`tests/`](../../../tests/README.md)): `test_cpu_jobs.py`,
`test_dispatch.py`, `test_quota.py`, `test_reconcile.py`, `test_cpu_files.py`, `test_daemon_kill.py`.
`test_real_podctl.py` runs the real command against its offline provider.

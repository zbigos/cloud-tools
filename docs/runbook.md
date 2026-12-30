# Runbook

What to do when something costs money it shouldn't, or doesn't move. The daemon logs to
stderr. A CPU job's files are in `runs/<job id>/` next to the database.

## A pod is running that shouldn't be

```bash
podctl ls                 # everything you pay for, with its stop time
podctl destroy <pod id>
```

Pods named `orch-<job id>-<attempt>` belong to a CPU job; the first 12 characters of its
id are in the name. The daemon retries a failed destroy every 30 s, so look at the job
first: `cloudctl show <job id>`, field `note`.

If podctl says a pod "may exist and be billing", a create call failed and it couldn't
look the pod up. Search `podctl ls` for the name it gave.

A stopped pod may still be billed for its disk. Destroy it.

## A job is stuck in `queued`

`cloudctl show <job id>` has a `note` that says why. Usual reasons:

| note | what to do |
|---|---|
| none | `cloudctl scheduler start`, and allow automatic pod creation in the UI. The daemon must run with `--cpu-executor` |
| attempt N failed, next one after ... | no capacity. Wait, or cancel and use another shape (`podctl shapes`) |
| waiting for a sibling pod to finish | the agent's budget is held by its running pods. Wait, or raise it |
| waiting for vCPUs, waiting for GPUs | the account's limit is reached. `podctl ls` shows what uses it. If RunPod gave you more: `cloudctl settings max_vcpus N`, or `max_gpus` |
| ... CONCURRENCY_EXCEEDED | RunPod refused although it looked as if there was room: something that `podctl ls` doesn't show, like serverless workers, or a lower limit than in `cloudctl settings`. The job keeps trying |
| can't get the price | try `podctl price <shape>`; often a missing read key |
| could not shorten pod | RunPod refused a deadline change. Nothing starts until it works, so the budget is safe |

Also check `max_cpu_pods` in `cloudctl settings`.

## A job is stuck in another state

Look at `runs/<job id>/events.jsonl` for how far podctl got, and at `output.log` for the
job's own output. Cancelling is always safe: podctl destroys the pod, and the daemon
does it if podctl doesn't.

## Budget exhausted

The error has the numbers. To go on:

```bash
cloudctl budget <agent id> 20    # the new total, not an addition
cloudctl resume <agent id>       # only if the agent itself has ended
```

CPU jobs that failed for lack of money don't come back; the agent has to start them again.
If a job ended with "stopped at its deadline", it ran until its share was used up.

## Restarting the daemon

```bash
cloudctl restart
```

Safe at any time; running jobs are not disturbed. If it reports that the daemon did not
come back:

- "still running, see its log": usually the new code doesn't load, so it stayed on the old
  version. The log has the reason.
- "not running": start it by hand with the same options. CPU jobs went on without it.

If the page says NOT RESPONDING, look at the last error on the dashboard and in the log,
then `cloudctl restart`. If that doesn't help, `kill -9` the pid is safe as well.

On start, for each CPU job that was going:

| found | then |
|---|---|
| podctl finished meanwhile | the job gets its result |
| podctl still running | it is followed again |
| podctl died | its pod is looked up by id or name and destroyed, and the job fails. While `podctl ls` fails, nothing is decided |
| podctl was never started | the job goes back to the queue |

"another orchestrator is already using ..." means what it says; the message has the pid.

If the daemon has to stay down, note that pods stop at the last deadline they were given.
`podctl ls` shows it, and `podctl extend <pod id> 2h` moves it, outside the budget.

Under systemd, `KillMode=process` is needed, or stopping the unit kills the running jobs too:

```ini
[Service]
ExecStart=/path/to/venv/bin/orchestrator --cpu-executor --agent-http http://127.0.0.1:8088
ExecReload=/bin/kill -HUP $MAINPID
KillMode=process
Restart=on-failure
```

## The tunnel to the model is dead

Agents fail with "chat backend error". Check the pod with `podctl model status <pod id>`,
start the tunnel again on the same port, then resume the agents:

```bash
podctl model tunnel <pod id> --local-port 8088
cloudctl resume <agent id>       # goes on from its last turn
```

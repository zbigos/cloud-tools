# experiments

Real jobs used to try the system out. Nothing in the packages depends on them.

| Folder | What it is |
|---|---|
| [`raytracer/`](raytracer/) | Renders an image in slices on several CPU pods. Shows CPU jobs, and agents that start them |
| [`comic/`](comic/) | One agent has six child agents draw a comic, one panel each. Shows agents that start agents |

The `submit_agent.py` scripts only put a job into the daemon's database. It runs once a
daemon with a model works on that database and the scheduler is on. Both take
`--prompts a|b` to compare the two prompt sets; the
[cookbook README](../orchestrator/src/orchestrator/cookbook/README.md) says how to read
the comparison.

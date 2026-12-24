# comic

A six-panel comic drawn by agents. The parent agent starts one child agent per panel, one
after the other, passes on what happened so far, and puts the panels together. It tests
spawning child agents and handing files from child to parent.

| File | What it does |
|---|---|
| `submit_agent.py` | Queues the parent agent. Starts nothing by itself |
| `agent_prompt.md` | The task, prompt set A (the original) |
| `agent_prompt_b.md` | The same task, prompt set B |

```bash
podctl model tunnel <pod id> --local-port 8088             # in one terminal
orchestrator --agent-http http://127.0.0.1:8088            # in another
python experiments/comic/submit_agent.py --prompts a
```

Then start the scheduler and allow automatic pod creation in the UI. The child agents need
that, although they use the pod that is already running.

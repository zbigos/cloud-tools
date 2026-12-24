# raytracer

Renders a street scene in horizontal bands, one CPU pod per band, and joins them into one
image. There are three ways to run it:

| Command | What happens | Costs money |
|---|---|---|
| `python agent_demo.py` | A scripted "agent" goes through the whole loop in a real sandbox: write, test, spawn. Its CPU jobs stay queued | no |
| `python submit.py` | Queues the four jobs in `jobs/`, runs them and waits for the results | **yes, 4 pods** |
| `python submit_agent.py` | Queues a real agent that writes its own ray tracer and renders it in 16 slices | **yes, 16 pods and the model's pod** |

`submit.py --submit-only` leaves the jobs for a daemon that is already running. Without it,
`submit.py` runs its own scheduler and refuses to start next to a daemon.

| File | What it is |
|---|---|
| `raytracer.py` | The workload. Standard library only; prints `PROGRESS n` lines, which the UI shows |
| `stitch.py` | Joins the bands: `python stitch.py band0.ppm band1.ppm ... street.ppm` |
| `submit.py`, `submit_agent.py`, `agent_demo.py` | The three commands above |
| `jobs/*.json` | CPU job specs: `band0` to `band3`, and `full` for the whole image on one pod |
| `agent_prompt.md`, `agent_prompt_b.md` | The agent's task, prompt sets A and B |

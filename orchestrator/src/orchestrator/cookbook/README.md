# cookbook

Turns scanned pages of a handwritten recipe book into checked transcriptions and HTML pages, with a
chain of agent jobs. It is an application on top of the orchestrator, not part of the daemon.

One page goes through these stages, in order. Several pages can run at once.

| Stage | Who | What it does |
|---|---|---|
| prep | host | Straightens the scan and cuts it into views |
| transcribe | agent | Reads the page. Each word is certain, uncertain or given up |
| resolve | agent | Settles uncertain words from the text alone |
| validate | agent | Checks the result against the scan, and accepts it or lists issues |
| reread | agent | Only if there are issues: looks at those words again |
| build | host | Makes the HTML page |

After transcribe and validate, another agent reviews what that agent did. It can't fail the page.

The driver only creates jobs and waits. The daemon runs them, so it must be running, with
`--agent-http`. The agents get no shell, only tools such as `read_image`, `crop` and `validate`.

## Running it

```bash
python -m orchestrator --agent-http http://127.0.0.1:8000     # the daemon

# A small synthetic page, then the pipeline on it:
python -m orchestrator.cookbook synth /tmp/synth.png --variant 1
python -m orchestrator.cookbook run /tmp/synth.png --parallel 2 \
    --venv-python <python with cv2/scipy>
```

`run` picks up where it left off: a stage job that is running or finished is reused if the scan's
content, prompt, model, variant and inputs are all the same. `--fresh` starts over. Outputs are named
after the scan's file name, so give books that share page names their own `--transcripts-dir`,
`--work-root`, `--pages-dir` and `--reviews-dir`.

`--parallel` goes up to 3 pages at once, but the daemon runs one agent at a time unless you raise
`cloudctl settings max_in_flight_ml N`.

## Comparing prompts (A/B)

Prompt set `a` is the original and the default. Set `b` is a tighter rewrite:
stage prompts in [`prompts/b/`](prompts/README.md), system prompt in `agent/system_prompts/`.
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

## The code

| File | What it does |
|---|---|
| `cli.py` | The commands `synth`, `run` and `compare` |
| `driver.py` | Takes pages through the stages |
| `stages.py` | The agent stages: transcribe, resolve, validate, revise |
| `host_steps.py` | prep, build, and running toolkit scripts |
| `reviews.py` | The trace reviews, and whether the validator checked as much as it says |
| `stage_jobs.py` | One stage as one job: create or reuse it, wait, collect its files |
| `staging.py` | Runs in the daemon: copies a stage's inputs into the agent's workspace |
| `evidence.py` | Passes the crops that the transcriber cites on to the validator |
| `fixes.py` | Which issues need a reread, and applying its answers |
| `prompts.py` | Loads and fills in the stage prompts |
| `config.py` | `DriverConfig`, `PageResult`, and the tools of each stage |
| `compare.py`, `eval_runs.py` | The report on two runs, and the word-by-word comparison behind it |
| `synthetic.py` | Draws test pages whose text is known |

[`prompts/`](prompts/README.md) has the stage prompts and [`toolkit/`](toolkit/README.md) the scripts.

- What a stage needs travels in the job itself, in `MLJobSpec.context.state["cookbook"]`, because
  the driver and the daemon are different processes.
- `stage_jobs.fingerprint` decides whether a finished job is reused. Whatever changes the outcome of a
  stage must be part of it.
- An agent's output is untrusted. Only take files out of a workspace with `collect`.
- Some limits are enforced by the tools, not asked for in the prompts: `validate` wants the file read
  back first, and every cited crop opened. See [`agent/`](../agent/README.md).

Tests: `test_cookbook_*.py`, `test_stage_*.py`, `test_reread_fixes.py`, `test_promotion_evidence.py`,
`test_compare.py`.

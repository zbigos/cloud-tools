# Cookbook transcription pipeline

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
so UI-queued jobs obey the same GPU limit. An agent with a live child agent
doesn't count, or the child could never start. `read_trace` reads another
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

## Comparing prompts (A/B)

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

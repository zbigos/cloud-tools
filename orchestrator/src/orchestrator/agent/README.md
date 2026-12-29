# agent

Runs an ML-agent job: a language model that works on a task by calling tools, one per turn.

The scheduler calls `AgentRuntime.run(job_id)` in a thread per job. A run goes like this:

1. Store the system prompt and the task, unless an earlier run already did.
2. `resume.py` tidies up a conversation that a crash or a restart cut off.
3. The `prepare` hook copies inputs into the agent's workspace, `<agents_root>/<job_id>/workspace`.
4. Each turn: send the conversation to the model, find the one action in its reply, run the
   tool, store the result.
5. The job ends with `{"final": "..."}`, at `max_turns`, after too many
   useless replies in a row (`stuck.py`), on a model error, or when it is cancelled.

| File | What it does |
|---|---|
| `runtime.py` | The turn loop, and how a run starts and ends |
| `backends.py` | Talks to the model over HTTP, with retries. `ScriptedBackend` replays replies for tests |
| `prompt_builder.py` | Builds the system prompt for the tools a job has. Holds the text of variant "a" |
| `wire.py` | Turns the stored conversation into what is sent, with the images as data |
| `image_pool.py` | The numbered slots for images the model can see |
| `protocol.py` | Finds the action in a raw reply, or explains why there is none |
| `loops.py` | Detects replies that repeat themselves |
| `stuck.py` | How many bad or repeated replies are allowed, and what the agent is told |
| `resume.py` | Continues a stored conversation, and counts turns across runs |
| `turn_log.py` | Keeps the raw reply and reasoning of the last 50 turns |
| `run_totals.py` | Turns and tokens of a whole run, for comparing runs |
| `sandbox.py` | The bubblewrap jail that `exec` runs in, and its limits |

Subfolders: [`tools/`](tools/README.md) has the tools,
[`system_prompts/`](system_prompts/README.md) the prompt variants other than "a".

## Before you change something

- The agent is untrusted: its arguments, its files and its symlinks. See
  [docs/security.md](../../../../docs/security.md).
- The daemon can die between any two lines. A turn is stored as action, execution, result, and
  `resume.py` relies on that order.
- State that must survive a restart goes into the job's `MLContext.state`, not onto the runtime,
  which serves all jobs at once.
- Prompt "a" is the baseline of an A/B test. Its text must not change by accident, and
  `test_prompt_variants.py` compares its hash (without the tools that start jobs).
- The history holds only clean JSON actions. The model imitates whatever it sees there, so raw
  replies go to `turn_log.py`.

Tests: `orchestrator/tests/test_agent_*.py`, `test_sandbox*.py`, `test_prompt_*.py`,
`test_system_prompt.py`. Their fake sandbox and scripted agents are in `agent_helpers.py`.

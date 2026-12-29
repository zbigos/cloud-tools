# prompts

What the agents of the cookbook pipeline are told, one file per stage.

| File | Stage |
|---|---|
| `transcribe_prompt.md` | Read the page and write the transcription |
| `resolve_prompt.md` | Settle uncertain words from the text alone |
| `validator_prompt.md` | Check the result against the scan |
| `reread_prompt.md` | Look again at the words the validator doubts |
| `trace_review_prompt.md` | Read what another agent did, and report where it got confused |

The files here are variant "a", the original and the default. `b/` holds variant "b", a shorter
rewrite with the same file names and the same placeholders. `run --prompts a|b` chooses one, for the
system prompt too. [The cookbook README](../README.md#comparing-prompts-ab) says how to compare them.

`{name}` is replaced by [`prompts.py`](../README.md) with plain text replacement, because the prompts
contain JSON examples. `{tools}` becomes the list of tools the stage may use. A placeholder that
nobody fills is an error.

## Before you change something

- The variants are being compared, so don't edit them in passing. `test_prompt_variants.py` holds the
  hash of every file of "a". For a new idea, add a variant: a folder here, a name in `PROMPT_VARIANTS`
  in `ml.py`, and its system prompt in `agent/system_prompts/`.
- The filled-in prompt is part of a stage's fingerprint. After any change the stage runs again
  instead of reusing a finished job.
- Files are loaded by their exact name, so other files here, like this one, are never sent.

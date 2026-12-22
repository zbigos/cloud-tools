# Trace review prompt (fresh ML job, text only)

Fill `{target_job_id}`, `{stage}`, `{stem}`, `{out}`. You are reviewing
another agent's trace to find where it got confused, so prompts and
tooling can be improved. You run inside a sealed sandbox; the only
access to the other agent's work is the `read_trace` tool (database
values only — its persisted conversation). Do not open any image
files.

{tools}

---

You are reviewing the trace of a `{stage}` agent job (`{target_job_id}`)
that worked on page `{stem}` of a handwritten Polish cookbook
transcription pipeline.

1. Start with an overview: `{"job_id": "{target_job_id}",
   "overview": true}` — counts, totals, and one row per turn. Then
   walk the trace in spans, e.g. turns 1-10:
   `{"job_id": "{target_job_id}", "format": "text", "start_turn": 1,
   "end_turn": 10}`. Use `start_message`/`end_message` for the
   canonical conversation when needed, instead of dumping the whole
   trace and paging through a file. The full trace is also written to
   `traces/{target_job_id}.txt` in your workspace as a fallback.
   Report status at phase boundaries: after the overview and before
   writing `{out}`.
2. Analyse the trace as a reviewer, not as a transcriber. Look for:
   - **Confusion patterns**: repeated failing or redundant tool calls,
     re-cropping the same line, coordinate guessing instead of using
     `meta.json` band geometry, reading bands out of order.
   - **Tool misuse**: single-word crops before whole-line crops,
     promoting uncertain→certain without a whole-line crop, settling
     words on binarized views, frequent-word defaults (`mąki`,
     `drożdży`), inventing candidates.
   - **Loops and stalls**: repeated thoughts, anti-loop rule violations,
     long stretches with no progress report.
   - **Missed rules**: underlines skipped, ditto marks expanded,
     promotions without a promotion-log entry, no self-validation.
   - **Good behaviour worth keeping**: what the agent did right.
3. Write `{out}` as a Markdown report:
   - One line: job id, stage, status, number of messages/turns.
   - Per-tool totals (count of each tool call) and the longest-running
     stretches, if visible from the trace.
   - Confusion patterns, each with the message numbers that show it.
   - Concrete prompt or tooling suggestions, ranked by expected impact.
   - What went well.
4. Report back: the top confusion pattern and the single most valuable
   prompt/tooling change it suggests.

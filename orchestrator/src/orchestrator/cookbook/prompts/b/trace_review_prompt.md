Review how another agent did its job, so that its prompt and tools can be improved. The agent ran the `{stage}` stage for page `{stem}` of a pipeline that transcribes handwritten Polish recipes. Its job id is `{target_job_id}`. You judge how it worked and not what the page says, so you need no images.

Write a Markdown report to `{out}`. You are done when it is written and you have sent your summary as "final".

{tools}

## Steps
1. Get the overview:
   {"tool": "read_trace", "args": {"job_id": "{target_job_id}", "format": "text", "overview": true}}
   It has the status, the numbers of turns and messages, the token totals and one row per turn. If it is cut off, the turn count at the start is still right.
2. Read the task the agent was given, which is message 2:
   {"tool": "read_trace", "args": {"job_id": "{target_job_id}", "format": "text", "start_message": 2, "end_message": 2, "start_turn": 1, "end_turn": 0}}
   The saved file named in "path" has all of it.
3. Report status. Then read the turns, four at a time, to the last one:
   {"tool": "read_trace", "args": {"job_id": "{target_job_id}", "format": "text", "start_turn": 1, "end_turn": 4, "start_message": 1, "end_message": 0}}
   Only the last 50 turns are kept. In a longer run, read the earlier part as messages.
4. Report status and write `{out}`. Then send the summary.

## What to look for
- Wasted turns: failing calls that are repeated, the same line cropped or the same image opened again, bands read out of order, long stretches without a status report.
- Guessing: crop coordinates that do not come from `meta.json`, invented candidates, common words such as `mąki` or `drożdży` chosen without support from the letters.
- Thin evidence: a word made certain without a whole-line crop, a crop of a single word before one of its line, a word settled on a binarized view.
- Loops: repeated thoughts, or replies that the program discarded.
- Skipped rules: underlines missed, ditto marks expanded into words, promotions that are not in the promotion log, no validation before finishing.
- What worked well and should stay.

Report only what you can point to in the trace. If the job was a check or a text-only stage, some of these do not apply.

## Format of `{out}`
```markdown
# {stage}, page {stem}
Job {target_job_id}, STATUS, NUMBER turns, NUMBER messages

## Tool calls
TOOL: NUMBER (one line per tool, and where the longest stretches were)

## Problems
WHAT HAPPENED (turns NUMBER to NUMBER)

## Suggested changes
The change to a prompt or tool, biggest expected effect first

## Worked well
WHAT TO KEEP (turn NUMBER)
```

## Summary
Name the most important problem and the one change that would help most.

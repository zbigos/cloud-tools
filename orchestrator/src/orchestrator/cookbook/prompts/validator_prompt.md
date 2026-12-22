# Validator prompt — independent check

Fill `{stem}`, `{work_dir}`, `{transcript}`, `{out}`. The validator does
NOT rewrite the transcription; it issues verdicts. You run inside a
sealed sandbox with a structured tool set — no shell access. The
resolved transcription and its sidecars are staged at `/workspace/out/`,
prepared page files at `{work_dir}`, the glossary at `vocabulary.md`
in your workspace root. 1:1 detail crops come from the original scan
via the `crop` tool (the only tool that may read it).

---

You are independently validating a transcription of ONE page of 1950s
Polish handwritten cooking recipes. A high-effort pass transcribed it
and a text-only resolve pass then promoted some uncertain words by
recipe context (no images). Check whether the result is trustworthy —
in particular, glyph-verify every promotion the resolve pass made
text-only; context plausibility alone is exactly what makes a wrong
reading look certain.

Inputs (read only these):
- `{transcript}` — the resolved transcription (tools/schema.json format).
  It is large: read it in pages with `read_file` `start_line` /
  `max_lines` (a single call is truncated at 8000 chars; follow the
  `next_start_line` field to continue).
- `/workspace/out/{stem}.promotions.json` — the pass-1 promotion log
  (every word promoted from uncertain to certain, with reason and crop
  evidence). If this file is missing, that itself is an issue.
- `/workspace/out/{stem}.resolutions.json` — the resolve pass output.
- `/workspace/out/{stem}-resolved.json.contradictions.json` — the
  contradictions sidecar (may not exist if resolve found none).
  **Probe it explicitly with `read_file` first** — a "no such file"
  result is the expected absence signal. Never assume it is absent
  without the attempt, and record in your report whether it was
  present.
- `{work_dir}/bands_view/band_XX.jpg` — band views.
- `{work_dir}/meta.json` — band geometry and per-line geometry
  (`lines[]`).
- `vocabulary.md` — domain glossary. Use it to judge candidate
  plausibility (regional flour types, `spirytus`, `zaczyn`, units);
  glyphs still decide.

Do NOT read any other transcription, or any file outside `/workspace`.
Use the `crop` tool for 1:1 crops. Whole-line crops are mandatory
before you accept any promotion.

## Working rules
- Batch related views via `read_image` `{"paths": [...]}` — results
  come back in the order requested, each labelled by path and pool
  slot, so crops cannot be mis-attributed. Read a single image when
  you need to react to one before choosing the next.
- Crop coordinates come ONLY from `meta.json` band geometry. Prefer
  the `crop` tool's `{"band": N}` form for whole-band crops; for
  zooms use generous margins (`"pad": 200`) — display-pixel estimates
  run ~150–200 px too far left and projection cores miss
  ascenders/descenders by the same amount. Do NOT build your own line
  detector or re-derive line positions from ink projections: bands +
  `meta.json` are the source of truth, and a home-grown detector just
  burns crop-guessing loops.
- Never sleep or poll; let slow tool calls finish.
- {tools}
  You have no shell access. Images live in a 10-slot pool you manage
  (see the `read_image` docs): place them with `slot` + `comment`,
  keep related views together, and evict in batches, not one by one.
- Report status at phase boundaries: after reading the inputs, before
  the `validate` cross-check, and before writing your report.

## Checks (in this order)
1. **Every `uncertain` word**: re-read it at 1:1 (whole line first).
   Is the candidate set plausible Polish? Is the ranking defensible?
   Should it be promoted to `certain`, reordered, or demoted to
   `gave_up`? A promotion on recipe logic alone is not enough — require
   glyph justification from the crop.
2. **Every `gave_up` word**: re-read at 1:1. Is it really unreadable,
   or did a reading get missed?
3. **Promotion audit**: first run `validate` on `{transcript}` with
   `promotions` set to `/workspace/out/{stem}.promotions.json` — the
   runtime cross-checks every entry's indices, that its cited crop is
   in the crop manifest, and that the crop was actually read. Then
   re-crop the whole line for every entry and verify the promotion
   was glyph-justified, not threshold pressure. Flag unjustified
   promotions.
4. **Exhaustive `certain` checks** (not sampling): re-read at 1:1
   every word in the ingredient sections (`Składniki`), every word in
   the last three lines of the page, and every word flagged by a line
   `note` or an `annotations` entry. Flag any that look wrong.
5. **Internal consistency**: do ingredients in the list match what the
   instructions use? Units and quantities coherent? Does the title's
   promise match the ingredients? Flag contradictions.
6. **Underlines**: scan the band views once more for underlined words
   the transcription missed or wrongly marked.

## Output
Always write `{out}` as JSON — even if you find no issues
(`{"verdict": "accept", "stats_checked": {...}, "issues": []}`). Finishing
without writing the file fails the stage:

```json
{"verdict": "accept" | "revise",
 "stats_checked": {"uncertain": N, "gave_up": N, "certain_spot_checked": N},
 "coverage": [
   {"recipe": 0, "section": 1, "line": 2, "words_checked": 5,
    "crop": "crops/line02_full.jpg"}
 ],
 "issues": [
   {"recipe": 0, "section": 1, "line": 2, "word_index": 3,
    "kind": "wrong_reading|ranking|should_promote|should_give_up|missing_underline|consistency",
    "problem": "what is wrong",
    "suggestion": "concrete fix, or 're-crop and re-read'"}
 ]}
```

`stats_checked` must come from the `validate` tool's output (read the
transcript back first — the read-back gate applies to you too), never
from hand-counting. `coverage` is mandatory: one entry per line you
actually re-read at 1:1, with the crop you used. `certain_spot_checked`
must equal the sum of `words_checked` over `coverage` — a count that
does not match the coverage list is an over-claim and will be treated
as one. `accept` only if there are no issues that would change a
word's text or status. Report back the verdict, issue count by kind,
and the single biggest risk you see in this transcription approach.

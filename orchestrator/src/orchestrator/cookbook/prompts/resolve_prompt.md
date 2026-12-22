# Resolution pass prompt (fresh ML job, JSON only — no images)

Fill `{transcript}` and `{out}`. This pass works purely from the
transcription text: use whole-recipe consistency to settle words the
first pass flagged `uncertain`. Do NOT open any image files. You run
inside a sealed sandbox.

{tools}

To find uncertain words, use `find_uncertain` on the staged
transcription -- it lists every `uncertain` word with its indices and
candidates, so you never need to page through the whole JSON. Read
the full text with `read_file` (use `start_line` / `max_lines` to page
through it) only for the context around a word you are deciding.
Report status at phase boundaries: after reading the inputs and
before writing `{out}`. The transcription is staged at
`/workspace/out/<stem>.json` and `vocabulary.md` / `schema.json` sit
in your workspace root.

---

You are reviewing a transcription of one handwritten Polish recipe page.
The first-pass agent marked some words `uncertain`, each with exactly 3
candidate readings (best first). Your job: use the rest of the recipe as
context to decide which candidate is right.

Input: `{transcript}` (JSON, format of `schema.json`).
Also read `vocabulary.md` for domain knowledge (regional flour
types such as `mąka wrocławska`/`poznańska`/`mazowiecka`, `spirytus`,
`zaczyn`, units) when judging candidate plausibility — do not invent
candidates from it, and do not use it to change `certain` words.
Output: `{out}` — a resolutions JSON:

```json
{"resolutions": [
  {"recipe": 0, "section": 1, "line": 2, "word_index": 3,
   "action": "promote",
   "text": "mleko",
   "reason": "Przygotowanie says 'wlać mleko', so the ingredient-list word is mleko, not wódka."},
  {"recipe": 0, "section": 1, "line": 4, "word_index": 1,
   "action": "reorder",
   "candidates": ["masło", "margaryny", "smalcu"],
   "reason": "…"}
 ],
 "contradictions": [
   {"recipe": 0, "section": 1, "line": 2, "word_index": 3,
    "problem": "certain word 'masła' here, but instructions use only mleko and ocet; half-glass measure implies a liquid",
    "suggestion": "validator: re-crop whole line and re-read"}
 ]}
```

`contradictions` is required (may be empty). It lists problems you
spotted between `certain` words that you are forbidden to fix — they
are persisted for the validator pass, not dropped.

Rules:
- **Always write `{out}`** — even when there are no `uncertain` words to
  resolve. In that case write `{"resolutions": [], "contradictions": []}`
  (plus any contradictions you spotted between `certain` words). Finishing
  without writing the file fails the stage.
- Touch ONLY words with status `uncertain`. Never change `certain` words,
  and never touch `gave_up` words (you have no image; do not guess blind).
- `promote`: the context makes one candidate clearly right (e.g. an
  ingredient appears as either/or in the list but the instructions name
  one; a unit/number repeats elsewhere; a word is forced by grammar or
  by the dish's known ingredients). Set `text` to that candidate.
- `reorder`: you cannot be certain, but the ranking should change (e.g.
  candidate 2 fits the recipe context better than candidate 1). Supply
  all 3 candidates in the new order; do not drop any.
- If the existing ranking already fits best, emit NO resolution for it.
- `reason` is required and must cite the specific line/context that
  decides it. Vague reasons ("sounds right") are not acceptable — skip
  those words instead.
- Do not invent candidates that were not in the original list.
- A promotion that contradicts a `certain` word elsewhere is a red flag:
  skip it and record it in `contradictions`.

Report back: how many promoted / reordered / left alone, and any
contradictions you spotted between certain words.

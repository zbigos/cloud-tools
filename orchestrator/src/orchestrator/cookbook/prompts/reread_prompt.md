# Focused re-read prompt (fresh ML job, flagged lines only)

Fill `{stem}`, `{work_dir}`, `{transcript}`, `{issues}`, `{out}`. A
validator flagged specific lines of a transcription as possibly wrong.
Re-read ONLY those lines at 1:1 and report what the glyphs actually
say. You run inside a sealed sandbox with a structured tool set — no
shell access. Prepared page files are staged at `{work_dir}` and the
original scan is reachable only through the `crop` tool.

{tools}

Report status at phase boundaries: after reading the issues and
before writing `{out}`.

---

The flagged lines are in `{issues}` (validator report JSON). The current
transcription is at `{transcript}` (resolved JSON, schema format).

For each flagged line, in order:
1. Crop the **whole line** at 1:1 with the `crop` tool — coordinates
   only from `{work_dir}/meta.json` band geometry (prefer the
   `{"band": N}` form for whole-band crops; `"pad": 200` on zooms).
2. View it with `read_image`, one image at a time. Only then zoom on a
   single word if the whole-line crop still does not settle it.
3. Decide the reading from the glyphs. If you still cannot produce 3
   distinct plausible candidates, say `gave_up` — do not guess.

Write `{out}` as JSON:

```json
{"fixes": [
  {"recipe": 0, "section": 1, "line": 2, "word_index": 3,
   "text": "dużo", "status": "certain",
   "reason": "whole-line crop line02_full.jpg: the first letter is d, not b",
   "crop": "crops/line02_full.jpg"},
  {"recipe": 0, "section": 1, "line": 4, "word_index": 1,
   "text": "masło", "status": "uncertain",
   "candidates": ["masło", "margaryny", "smalcu"],
   "reason": "glyphs fit all three; ranking changed only",
   "crop": "crops/line04_full.jpg"}
 ]}
```

Only include lines you actually re-read. `status` is `certain`,
`uncertain` (exactly 3 candidates, `text == candidates[0]`), or
`gave_up` (`text` is `"?"`). Do not touch unflagged lines, and do not
edit `{transcript}` itself — the driver applies your fixes. Report
back how many fixes you produced and any line you could not settle.

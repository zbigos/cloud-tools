Read a few words of the handwritten Polish recipe page `{stem}` again. A checker thinks that they may be wrong in the transcription. Decide from the letters on the scan what they say.

Write your decisions to `{out}`. A program applies them, so you do not change the transcription. You are done when `{out}` covers every flagged word that you could decide, and you have sent your summary as "final".

{tools}

## Inputs
- `{issues}`: the list of flagged words. Each entry has the word's recipe, section, line and word_index, the kind of problem, and a suggestion.
- `{transcript}`: the current transcription. The indices in the issues are positions in this file, counted from 0.
- `{work_dir}/meta.json`: positions of the text lines (`lines`) and bands (`bands`) in the scan, counted from 0. These line numbers are the ones `crop` uses, and they are not the ones in the issues.
- `{work_dir}/bands_view/band_00.jpg` and so on: strips of the page, to find where a flagged line is.

## Steps
1. Read `{issues}`, `{transcript}` and `{work_dir}/meta.json`. Report status.
2. Find each flagged line in the band views and match it to an entry in `lines`. The detection can miss a line or join two.
3. Crop all the flagged lines in one `crop` call ("pad": 200) and open the crops. For a line that has no entry of its own, crop its band instead.
4. Decide each flagged word from its whole-line crop. If that does not settle it, zoom in on the word once, with coordinates worked out from the position of its line or band in `meta.json`. The checker's suggestion is a hint and not evidence.
5. Report status and write `{out}`. Then send the summary.

## Rules
- "certain": the letters in the whole-line crop show this word.
- "uncertain": exactly three different candidates, best first, all real Polish words. "text" is the first of them.
- "gave_up": three candidates do not come to you on the first try. "text" is "?".
- Keep the period spelling, the Polish letters and any mistakes as written.
- Include only flagged words whose line you opened in this run. If the current reading is right, include it with that text and say so in the reason.
- For a "missing_underline" issue, add "underlined": true or false to the entry, as you see it on the scan. Such an entry needs no "text" or "status" if the reading does not change. Leave "underlined" out of the other entries.

## Format of `{out}`
```json
{"fixes": [
  {"recipe": 0, "section": 1, "line": 2, "word_index": 3, "text": "WORD1", "status": "certain",
   "reason": "the first letter has a stem and no loop", "crop": "{work_dir}/crops/line05.jpg"},
  {"recipe": 0, "section": 1, "line": 4, "word_index": 1, "text": "WORD2", "status": "uncertain",
   "candidates": ["WORD2", "WORD3", "WORD4"],
   "reason": "the ending is faded and fits all three", "crop": "{work_dir}/crops/line07.jpg"},
  {"recipe": 0, "section": 1, "line": 0, "word_index": 2, "underlined": true,
   "reason": "a stroke runs under the whole word", "crop": "{work_dir}/crops/line03.jpg"}]}
```
If there is nothing to include, write `{"fixes": []}`.

## Summary
Say how many fixes you made, which words you could not settle, and which underlines you changed.

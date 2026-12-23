Check a transcription of one page of handwritten Polish cooking recipes from the 1950s. The page id is `{stem}`. Someone else transcribed it from the scan. Then a second pass, which could not see the scan, settled some doubtful words from the context of the recipe. A reading that fits the context can still be wrong, so compare the words with the scan.

Write your report to `{out}`, even if you find nothing wrong. You do not change the transcription. You are done when the report is written and you have sent your summary as "final".

{tools}

## Inputs
Use only these:
- `{transcript}`: the transcription to check.
- `out/{stem}.promotions.json`: words the transcriber doubted and then settled or gave up on, with reasons. The crops it cites are in your workspace, at the paths it gives.
- `out/{stem}.resolutions.json`: words the second pass settled or reordered from context alone.
- `out/{stem}-resolved.json.contradictions.json`: conflicts the second pass noticed. This file is only there if it found some. Try to read it: "no such file" means that there were none.
- `{work_dir}/meta.json`: positions of the text lines (`lines`) and bands (`bands`) in the scan, counted from 0.
- `{work_dir}/bands_view/band_00.jpg` and so on: full-width strips of the page in reading order.
- `vocabulary.md`: words and units to expect. It tells you what is plausible, and the letters decide.

A "line" in the transcription is a position inside a section. A line number for `crop` is a position in `meta.json`. They count different things, so check that a crop shows the line you meant.

## Steps
1. Read the text inputs, `{transcript}` to its end. If the promotions file is missing, that is an issue in itself. Report status.
2. Run `validate` with "path": "{transcript}" and "promotions": "out/{stem}.promotions.json". Take the numbers of uncertain and gave_up words from its output. It also checks that you have opened every crop the promotions cite, so open them first with `read_image`, as many per call as fit. What it still reports is a real issue: wrong indices, wrong text, a missing reason, or a cited crop that does not exist.
3. Crop the lines you need for steps 4 to 7 in one `crop` call ("pad": 200, "out_dir": "{work_dir}/checks") and open them in groups. The line detection can miss a line or join two. If a line has no entry of its own, crop its band instead.
4. Check every uncertain word. Are its three candidates real Polish words that the letters could show? Is the best one first? Should it be certain, or gave_up?
5. Check every gave_up word. Can it be read after all?
6. Check every entry in the promotions and every "promote" entry in the resolutions against its whole-line crop. Report each one that the letters do not support, however well it fits the recipe.
7. Check every word in the `Składniki` sections, every word in the last three lines of the page, and every word that a line "note", an annotation or a contradiction points to. Check all of them and not a sample.
8. Check that the recipe agrees with itself: the ingredients and the instructions, the units and amounts, and the title.
9. Go through the band views once more for underlined words that are not marked, or marked words that are not underlined.
10. Report status and write `{out}`. Then send the summary.

If a word stays unclear after one good look at its whole-line crop, report it as it is and go on.

## Format of `{out}`
```json
{"verdict": "revise",
 "stats_checked": {"uncertain": 4, "gave_up": 1, "certain_spot_checked": 5},
 "coverage": [
  {"recipe": 0, "section": 1, "line": 0, "words_checked": 3, "crop": "{work_dir}/checks/line02.jpg"},
  {"recipe": 0, "section": 1, "line": 1, "words_checked": 2, "crop": "{work_dir}/checks/line03.jpg"}],
 "issues": [
  {"recipe": 0, "section": 1, "line": 1, "word_index": 0, "kind": "wrong_reading",
   "problem": "the crop shows a descender, which the transcribed word does not have",
   "suggestion": "crop the whole line again and read it again"}]}
```

- "verdict" is "accept" if no issue would change the text or the status of a word, and "revise" otherwise.
- "coverage" has one entry for every line you read in a full-resolution crop, and no others. "words_checked" is the number of its certain words that you checked.
- "certain_spot_checked" is the sum of all "words_checked". The program adds them up and flags a report where the two differ.
- "kind" is wrong_reading, ranking, should_promote, should_give_up, missing_underline or consistency.
- If you found nothing, "issues" is `[]`. The other fields are still needed.

## Summary
Give the verdict, the number of issues of each kind, whether the contradictions file was there, and the biggest risk you see in how this transcription was made.

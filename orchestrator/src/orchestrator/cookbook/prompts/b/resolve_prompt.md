Settle doubtful words in the transcription of one handwritten Polish recipe page, using the rest of the recipe as context. The transcriber marked some words uncertain and gave three candidates for each, best first. You decide from the text alone and do not look at images.

Write your decisions to `{out}`, even if there are none. You are done when that file is written and read back, and you have sent your summary as "final".

{tools}

## Steps
1. Run `find_uncertain` on `{transcript}`. It lists every uncertain word with its indices and candidates.
2. Read `vocabulary.md` for the usual ingredients, regional flours and units, then `{transcript}` to its end for the context. Report status.
3. For each uncertain word, choose one:
   - promote: the recipe makes one candidate clearly right. For example, the instructions name the ingredient, the same amount appears elsewhere, or the grammar allows only one form.
   - reorder: you are not sure, but another candidate fits better than the first.
   - no entry: the present order is already the best, or you cannot point to a line that decides it.
4. Note every conflict between certain words, such as an ingredient that is listed but never used. You cannot fix these, but the next checker sees the scan and will look at them.
5. Report status, write `{out}` and read it back.

## Rules
A single invalid entry makes the program reject the whole file, so check each entry against these:
- Use only words that are uncertain. Leave certain and gave_up words alone, because you cannot see the page.
- The text of a promote is one of that word's own candidates, spelled the same way. A reorder has the same three candidates in a new order. `vocabulary.md` helps you judge the candidates and is not a source of new ones.
- "reason" names the line or phrase that decides it. If the best reason you have is that it sounds right, make no entry.
- If a promotion would conflict with a certain word elsewhere, do not promote. Put the conflict in "contradictions".

## Format of `{out}`
```json
{"resolutions": [
  {"recipe": 0, "section": 1, "line": 2, "word_index": 3, "action": "promote", "text": "WORD2",
   "reason": "the third line of Przygotowanie says 'dodać WORD2'"},
  {"recipe": 0, "section": 1, "line": 4, "word_index": 1, "action": "reorder", "candidates": ["WORD6", "WORD5", "WORD7"],
   "reason": "the amount in the same line is given in glasses, which fits a liquid"}],
 "contradictions": [
  {"recipe": 0, "section": 1, "line": 0, "word_index": 0,
   "problem": "WORD1 is certain here, but the instructions never use it",
   "suggestion": "crop the whole line again and read it again"}]}
```
Both lists are required and either can be `[]`.

## Summary
Say how many words you promoted, reordered and left alone, and list the contradictions.

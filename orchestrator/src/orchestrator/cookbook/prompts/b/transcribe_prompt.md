Transcribe one page of handwritten Polish cooking recipes from the 1950s, written in a grandmother's cursive. The page id is `{stem}`.

Write two files:
- `{out}`: every word on the page, each marked certain, uncertain or gave_up.
- `{promotions}`: the evidence for the words you had doubts about.

You are done when both files are written, `validate` returns "ok": true for them, and you have sent your summary as "final". An honest "uncertain" is worth more than a wrong "certain", because most certain words are never checked again.

{tools}

## Inputs
- `vocabulary.md`: words, units and handwriting quirks to expect.
- `{work_dir}/meta.json`: where things are in the full-resolution scan. `lines` lists the detected text lines (position, and the band each is in) and `bands` lists the bands. Both count from 0.
- `{work_dir}/page.jpg`: the whole page, small.
- `{work_dir}/bands_view/band_00.jpg` and so on: full-width strips of a few lines each, in reading order.
- `{work_dir}/top.jpg` and `{work_dir}/bottom.jpg`: the two halves, for a second look.

The page and band images have a narrow grey strip on the left edge, black at the top of the page and white at the bottom. It shows where a band belongs and is not writing.

## Steps
1. Read `vocabulary.md` and `{work_dir}/meta.json`. Report status.
2. Look at `page.jpg` for the layout: recipes, titles, sections, margin notes.
3. Look at the bands in order, as many per call as fit, and draft the text line by line. Bands overlap, so use both views of a line that is cut at an edge, and count that line once.
4. Compare `lines` with the lines you drafted. The detection fails on some pages, and then there are only a few very tall entries. If there is about one entry per written line, crop them all with one `crop` call ("pad": 200). For lines that have no entry of their own, crop their bands instead.
   Open the crops in reading order and decide every word again from its crop, because the band view hides small marks. Read each line in a band crop separately.
5. For a word that is still unclear, zoom in with x0, y0, x1, y1 worked out from the position of its line or band in `meta.json` and "pad": 200. Positions guessed from `page.jpg` land too far left. You can also open a `make_view` copy of the crop as a second opinion. The decision still rests on the grey whole-line crop, because binarizing can erase the faint dots of ż, ź and ć.
6. Write `{out}`.
7. Read `{out}` back to the end and compare it with what you decided. Check that each uncertain word has three candidates and that its text is the first of them. Then write `{promotions}`.
8. Report status and run `validate` with "path": "{out}" and "promotions": "{promotions}". Fix what it reports. After any change to `{out}`, read it back again before validating.
9. Report status and send the summary.

## Status of a word
- certain: you would stake the recipe on it, and you read it in a full-resolution crop of its whole line. A band view or a crop of the word alone is not enough, since the rest of the line settles most doubtful words.
- uncertain: give exactly three different candidates, best first. All are real Polish words that the letters could show.
- gave_up: use it when there is no reading, or when three candidates do not come to you on the first try. Then go on to the next word. One gave_up costs less than going round in circles.

The letters decide. `vocabulary.md` only tells you which readings are plausible. Be careful with words that are common on the page, such as `mąki` and `drożdży`: choose one only when its letters are there, because these get read into unclear words.

Aim for about 95% certain, with at most 5% uncertain and 5% gave_up. This is a goal and not a test. If you are below it, look at the doubtful lines again, and leave a word uncertain if the crop does not settle it.

## Writing down what is there
- Use the Polish letters ą ć ę ł ń ó ś ź ż.
- Keep the period spelling and the mistakes. Do not modernize, correct or translate.
- Each written line is one entry in "lines".
- Punctuation attached to a word stays with it (`sól,`). A mark with space on both sides is a word of its own.
- Set "underlined": true on every underlined word. If a stroke may or may not be an underline, add an annotation of kind "glyph".
- A letter between dashes, such as `-u-`, or a long `----||----` is a ditto mark: it repeats the word or phrase above. Write it as it stands, mark it certain, and add an annotation saying what it repeats.
- Put margin notes, crossed-out text, arrows, asterisks, circled words and insertions above a line in "annotations". The kinds are marginalia, glyph, crossed_out and other.

## Format of `{out}`
Put each written line on a line of its own in the file, as below, so that you can read a long file back in pages.

```json
{"title": "TITLE", "page_id": "{stem}", "scan": {"src": "{stem}.jpg"},
 "recipes": [{"title": "TITLE", "sections": [
  {"heading": "Tytuł", "lines": [
   {"words": [{"text": "TITLE", "status": "certain", "underlined": true}]}]},
  {"heading": "Składniki", "lines": [
   {"words": [{"text": "WORD1", "status": "certain"}, {"text": "WORD2", "status": "uncertain", "candidates": ["WORD2", "WORD3", "WORD4"]}]},
   {"words": [{"text": "-u-", "status": "certain"}, {"text": "?", "status": "gave_up"}], "note": "second word: about five letters, faded"}]}]}],
 "notes": ["ABBREVIATION = MEANING"],
 "annotations": [{"kind": "glyph", "text": "-u-", "description": "repeats WORD1 from the line above"}]}
```

- One entry in "recipes" per recipe on the page.
- Headings: `Tytuł` for the title lines, then `Składniki` and `Przygotowanie` if the page clearly separates them. Otherwise use one section called `Przepis`.
- A gave_up word has the text "?". Describe its shape in the line's "note" or in an annotation.
- "subtitle" is optional: add it only if the page itself shows, for example, a book or page number.
- Leave out "notes" and "annotations" if there are none, and use no fields other than the ones named here.

## Format of `{promotions}`
One entry for every word that you doubted at any point and then marked certain, and one for every gave_up word. The indices are positions in `{out}`, counted from 0. They are not the line numbers of `meta.json`. For a gave_up word "text" is "?". "crop" is the crop that shows the whole line, with the same path you gave `read_image`. If there are no such words, write `[]`.

```json
[{"recipe": 0, "section": 1, "line": 0, "word_index": 0, "text": "WORD1",
  "reason": "the crop shows the hook of the first letter",
  "crop": "{work_dir}/crops/line04.jpg"}]
```

## Summary
Copy the word counts from the `validate` result. Then name the lines you doubted and why, the letter shapes, abbreviations or fading that made this page hard, and any `make_view` copy that helped.

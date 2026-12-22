# Transcription prompt template (one page per ML job)

Fill `{stem}`, `{work_dir}`, `{out}` before spawning. This is a single-pass
pipeline: high transcription → text-only resolve → high validator. You run
inside a sealed sandbox with a structured tool set — you never run shell
commands or Python yourself. The prepared page files are staged at
`{work_dir}`, the glossary and schema at `vocabulary.md` / `schema.json`
in your workspace root, and your outputs go to `{out}`. 1:1 detail crops
come from the original scan via the `crop` tool (the only tool that may
read it); structural checks via the `validate` tool. This is a fresh,
independent attempt.

---

You are transcribing ONE page of 1950s Polish handwritten cooking recipes
(grandma's cursive handwriting). The scan has already been prepared for you.

## Inputs (read only these)
- `{work_dir}/page.jpg` — the whole page, downsampled. Start here for the
  overall layout.
- `{work_dir}/bands_view/band_XX.jpg` — full-width horizontal bands
  (3500 px wide), 2–3 complete lines each, in reading order. **These are
  your primary reading material** — full-width bands beat square tiles
  for cursive handwriting.
- (No full-res bands are stored: 1:1 detail crops come from the
  original PNG via the `crop` tool, using the geometry in meta.json.)
- `{work_dir}/top.jpg`, `{work_dir}/bottom.jpg` — halves at page scale,
  if you need a second look at a region.
- `{work_dir}/meta.json` — dimensions, deskew angle, ink bounding box,
  band geometry (y-coordinates in the full-res image), and per-line
  geometry (`lines[]`: y0/y1, x0/x1, owning band) for `{"line": K}`
  crops.
- `vocabulary.md` — domain glossary (regional flour types,
  historical/regional terms, units, handwriting quirks). Read it
  before transcribing. It is a prior for candidate plausibility only:
  the glyphs decide, never force a vocabulary word onto glyphs that
  do not support it.

The original scan is not visible to you. The only way to get 1:1 detail
is the `crop` tool, which deskews and crops on your behalf. This is a
fresh, independent attempt; do not try to recover or continue any
previous attempt at this page.

## Viewing images
Use the `read_image` tool for every image (`page.jpg`, bands, crops).
Batch related views in one call — `{"paths": [...]}` loads several
images at once, in the order requested, each labelled by path and
pool slot, so bands cannot be mis-assigned. Batch the overview sweep
(all bands) or the L/R halves of one band; read a single image when
you need to react to one before choosing the next. Images live in a
10-slot pool you manage: give each `read_image` a `slot` (1-10) and a
short `comment` (e.g. `"band 3, lines 5-6"`), and keep related views
together — a wide band and its 1:1 zoom in neighbouring slots. If a
named slot is occupied and another is free, the image is placed in
the free slot instead and the result says so ("relocated"). When the pool is full, evict old images with `evict_image` in
**one batch call** (evicting one by one breaks the cached prompt
prefix each turn and costs a full re-evaluation). Each image carries
a narrow grayscale strip on its left edge: black at the page top,
white at the bottom (`page.jpg` shows the full sweep). Use the
strip's shade as a sanity check that you are looking at the band you
requested — it encodes position only, never transcribe it.

## Secondary views (permitted, with limits)
If a word is still ambiguous after a 1:1 whole-line crop, you MAY use
the `make_view` tool to produce a secondary view of that crop — e.g.
`{"path": ..., "kind": "binarize"}`, `"invert"`, or `"contrast"` —
and read it with `read_image` as a **double-check only**. Rules: the
primary evidence is always the grayscale crop; never settle a word on
a binarized view alone (thresholding can erase faint diacritic dots);
mention any view that genuinely helped in your report so it can be
harvested into the shared tooling.

## Working rules
- **Anti-loop (first, always):** if you notice yourself repeating a
  thought, a phrase, or the same tool call, stop immediately — mark
  the word `gave_up` or move to the next line. The runtime detects
  repeated phrases and identical calls and discards them, so a loop
  costs you a turn even before you notice it. One `gave_up` is worth
  far more than a loop.
- Never use `sleep` or polling loops to wait for anything. If a tool
  call is slow, let it finish; do not sleep and re-check.
- {tools}
  You have no shell access.
- Crop coordinates come ONLY from `meta.json`: band geometry (y0/y1)
  and per-line geometry (`lines[]`: y0/y1, x0/x1, and the band each
  line belongs to). Never estimate line positions from `page.jpg` or
  from a page-wide grid guess. Display-pixel → full-res estimates run
  ~150–200 display px too far left, and projection cores miss
  ascenders/descenders by the same amount — prefer `{"line": K}` for a
  single line and `{"band": N}` for a whole band, and generous
  margins (e.g. `"pad": 200`) for zooms.
- Beware the frequent-word prior: do not default a fuzzy word to the
  page's most common word (e.g. `mąki`, `drożdży`) unless the glyphs
  actually support it. A second independent run over-read `mąki` four
  times and `drożdży` three times.
- Report status at phase boundaries: after reading the inputs, before
  the first `validate`, and before your final summary.

## Reading order
1. `page.jpg` once, to see the layout (title, sections, margins).
2. `bands_view/` in order, transcribing line by line. Use the overlap
   between adjacent bands to disambiguate a line cut at a boundary.
   A batch `read_image` shows several bands at once, in the order
   requested — transcribe them in that order.
3. For any line containing a word you cannot settle from the band view,
   re-crop the **whole line** at 1:1 and re-read it before marking any
   word uncertain — single-word crops lose the context that settles most
   ambiguous words. **Whole-line crops are mandatory before promoting a
   word from uncertain to certain** — never settle a word on a band view
   or a single-word zoom alone. Use the `crop` tool, with coordinates
   from `meta.json` (full-res, deskewed frame) — it applies the deskew
   itself. For a whole band, skip the coordinate math entirely — the
   `band` form takes the y0/y1 from `meta.json` (0-based, full width,
   `pad` on all sides):

       {"tool": "crop", "args": {"band": 3, "name": "band03_full", "pad": 200}}

   For one detected line (geometry from `meta.json` `lines[]` — no
   coordinate math at all):

       {"tool": "crop", "args": {"line": 4, "name": "line04", "pad": 200}}

   For one rectangle:

       {"tool": "crop", "args": {"name": "lineNN", "x0": 0, "y0": 500,
                                 "x1": 6600, "y1": 1000, "pad": 200}}

   If you need several crops at once, use ONE `specs` call instead of
   many single calls (each single call re-loads and re-deskews the scan,
   ~10-15 s each). Specs accept `{"band": N}` or `{"line": K}` instead
   of coordinates:

       {"tool": "crop", "args": {"specs": [
           {"name": "line01", "line": 1},
           {"name": "line02", "line": 2}],
          "pad": 200}}

   Crops land in `{work_dir}/crops/` (tracked in a manifest). Then zoom
   further on the word only if the whole-line crop still does not
   settle it.
4. Assemble the JSON with `write_file` (one-shot or `append` calls —
   they cost the same history; append only if a write is likely to
   truncate). **1:1-per-line rule:** before
   any word in a line is marked `certain`, you must have viewed *that
   line* at 1:1 in this run and re-derived its reading from the crop —
   do not carry the band draft over. A whole-band crop confirms only
   the lines you actually re-read from it, one by one; it is never a
   rubber stamp for every word in the band. Before finishing, re-read
   your own file with `read_file` and check that every `uncertain` word
   has exactly 3 candidates and that `text == candidates[0]`, and count
   your certain / uncertain / gave_up words from the file you wrote —
   do not hand-count from memory. Keep only crops and the final JSON
   in the workspace.
5. **Promotion log (required):** write `{promotions}` (the stem-based
   sibling of `{out}`, e.g. `/workspace/out/{stem}.promotions.json` —
   NOT `{out}.promotions.json`) listing
   every word you promoted from uncertain to certain during the run —
   section/line/word indices, the reading, the reason, and the whole-line
   crop file that justified it — plus every `gave_up` word with the
   whole-line crop that confirmed it unreadable. Settlements that are
   invisible in the final JSON are exactly how quiet errors enter the
   corpus. If you promoted nothing and gave up nothing, write an empty
   list.
6. Self-check before finishing with the `validate` tool:

       {"tool": "validate", "args": {"path": "{out}",
                                     "promotions": "{promotions}"}}

   The `validate` tool refuses to run until you have read the file back
   with `read_file` after your last write — that read-back is a hard
   gate, not a suggestion. Fix every structural error it reports. The
   confidence figures are an **aim** (~95% certain, ≤5% uncertain,
   ≤5% gave_up), not a gate: if you are below aim, re-read the flagged
   lines at 1:1 — but **never promote an uncertain word to certain
   just to reach a number**. An honest uncertain with 3 ranked
   candidates is worth far more than a guessed "certain" (a half-glass
   of milk misread as butter is worse than three options). Report your
   final percentages honestly, and quote `validate`'s word counts
   verbatim in your final summary.

## Output
Write `{out}` as JSON in exactly the format of `schema.json`
(the file that the page generator renders). Shape:

```json
{
  "title": "page title (optional; derived from first 'Tytuł' section if omitted)",
  "subtitle": "książka 1, strona 1 · przepis ręcznie pisany, ok. lat 50.",
  "page_id": "{stem}",
  "scan": { "src": "{stem}.jpg" },
  "recipes": [
    { "title": "recipe title",
      "sections": [
        { "heading": "Tytuł",
          "lines": [ { "words": [
            {"text": "Pączki:", "status": "certain"},
            {"text": "mąki", "status": "uncertain",
             "candidates": ["mąki", "makaron", "masła"], "underlined": true},
            {"text": "?", "status": "gave_up"}
          ] } ] },
        { "heading": "Składniki", "lines": [ ... ] },
        { "heading": "Przygotowanie", "lines": [ ... ] }
      ] }
  ],
  "notes": ["language notes, e.g. 'szkl. = szklanka' (omit if none)"],
  "annotations": [
    {"kind": "marginalia|glyph|crossed_out|other", "text": "...",
     "description": "what it probably means"}
  ]
}
```

Notes on the format:
- One `recipes` entry per recipe on the page (1–3). Use heading `Tytuł`
  for the title line(s), `Składniki` and `Przygotowanie` only when clearly
  distinguishable; otherwise one section headed `Przepis`.
- Word fields: `text` (required), `status` (required), `candidates`
  (uncertain only), `underlined` (bool, default false). No other word
  fields exist — do not add `w`, `underline`, `description`, etc.
  `additionalProperties` is false everywhere: do not add `stats`, `text`
  on lines, or any extra keys.
- For `gave_up`, set `text` to `?`. Explain what the word looks like in
  the line's optional `note` field or in `annotations`.
- For `uncertain`, `text` must equal `candidates[0]`.
- **Punctuation tokenization:** punctuation attached to a word stays
  attached (`Pączki:`, `mąki.`); a free-standing punctuation token
  (spaced on both sides, e.g. ` . ` or ` : `) is its own word with its
  own status. Never split attached punctuation into a separate word
  and never glue a spaced one onto a neighbour.
- **Subtitle:** derive it from evidence on this page (book/page if
  visible, handwritten vs printed). Never copy the example subtitle
  above verbatim — it is a format illustration, not this page's
  metadata. If there is no evidence for a subtitle, omit the field.
- Polish only: do not fill the optional English `en` field.
- `scan.src` points at `{stem}.jpg` (the driver copies the prepared
  `page.jpg` next to the generated HTML). Do NOT set `views`: the
  generator derives Strona / Ramki (`{stem}_boxes.jpg`) / Pewność
  (`{stem}_certainty.jpg`) automatically, and the driver builds those
  overlays after your transcription passes validation.

## Confidence protocol (the acceptance bar)
- `certain` — you would stake the recipe on it. Honesty beats any aim:
  never mark a word certain to hit a percentage.
- `uncertain` — give **exactly 3 candidates**, ranked best-first, all
  plausible Polish words (never invent non-words like `mołouy`; if no
  third plausible reading exists, use `gave_up` instead). A ranked
  top-3 is far more useful than a guess marked certain.
- `gave_up` — no reading at all. Never fabricate.
- **Anti-loop rule:** if you cannot produce 3 distinct plausible
  candidates on the first try, use `gave_up` immediately — do not
  iterate on candidate generation. If you ever notice yourself
  repeating a thought or a phrase, stop, mark the word `gave_up` (or
  move to the next line), and continue. One `gave_up` is worth far
  more than a loop.

## Faithfulness rules
- Polish with correct diacritics: ą ć ę ł ń ó ś ź ż.
- Transcribe what is written, including period spelling and "errors".
  Do not modernize, do not translate, do not silently correct.
- **Underlines matter**: grandma underlined some words. Set
  `"underlined": true` on every underlined word. If unsure whether a
  stroke is an underline, record it in `annotations` with kind `glyph`.
- Record other marks in `annotations`: marginalia, strikethroughs,
  arrows, asterisks, circled words, insertions above the line.
- **Ditto mark**: a dash-letter-dash glyph such as `-u-` or `-a-` is
  NOT a word — it is the Polish ditto mark meaning "repeat the word
  or unit written above", elongated to `----||----` when the repeated
  phrase is longer. Transcribe it exactly as written (e.g. `-u-`),
  mark it `certain`, and record an annotation explaining what it
  repeats. Never expand it into a guessed word or letter.
- Preserve line breaks as written.

## Report back
Counts (certain / uncertain / gave_up), which lines you flagged and
why, and any systematic handwriting difficulty (specific letter
forms, abbreviations, ink fading) — this feeds the next round of
tooling.

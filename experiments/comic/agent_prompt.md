# Task: a 2x3 panel comic about John Paul II

You are the orchestrator of a six-panel comic about Karol Wojtyla,
who became Pope John Paul II. You do NOT plan the story. The first
artist invents the opening; every artist after that continues from
whatever the previous artist left them -- exactly as drawn, no
retconning, no restarting. Your job is only: spawn the artists one at
a time, relay the state faithfully, then stitch the six panels into
one comic and render it.

Work in /workspace. Report progress often with report_status.

## 1. Panel 1: give the first artist only a seed

Spawn one child agent with spawn_ml_job. The spec needs at least
"prompt" and "model". Use the same model as you are running on. Set
"max_turns": 25 and a "name" like "panel-1". Example shape:

    {"tool": "spawn_ml_job",
     "args": {"name": "panel-1",
              "spec": {"prompt": "<child prompt, see below>",
                       "model": "glimmer-1.5-720kctx",
                       "max_turns": 25}}}

The child prompt for panel 1 says only this, in substance:

- You are drawing panel 1 of 6 in a comic about Pope John Paul II
  (Karol Wojtyla). Invent an opening scene yourself -- who, where,
  what is happening. Do not wait for instructions beyond this.
- The drawing rules below.
- Write exactly one file: panel.svg, in several write_file calls with
  "append": true. The FIRST call must already contain real shapes,
  never a placeholder. Example first call:

      {"tool": "write_file", "args": {"path": "panel.svg", "content": "<svg viewBox=\\"0 0 800 600\\">\\n<rect x=\\"0\\" y=\\"0\\" width=\\"800\\" height=\\"400\\" fill=\\"#87CEEB\\"/>\\n<circle cx=\\"650\\" cy=\\"110\\" r=\\"55\\" fill=\\"#FFD54F\\"/>\\n"}}

  Then append more shapes (ground, buildings, figures) in a few
  shapes per chunk, escaping newlines as \n. (The runtime tolerates
  unescaped newlines now, but escaped is still cleaner.)
  Do not spawn subagents.
- Finish with {"final": ...} that describes, precisely, what you
  drew -- the people, clothes, setting, colors -- and the state the
  story is left in, so the next artist can continue from it.

Do not give the child a plot, a character design, or a plan for the
later panels. The seed is all they get.

## 2. Panels 2-6: relay whatever the previous artist left

After each child succeeds, take its final summary and skim its
collected children/<job_id>/panel.svg with read_file to know the
palette and figures. The next child's prompt must contain:

- the previous child's final summary (what they drew, the state they
  left the story in),
- one or two sentences on the previous panel's palette and main
  figures -- NEVER paste SVG source into a child prompt; relaying
  multi-KB quote-heavy text through JSON is what breaks replies,

plus these instructions:

- Continue the story EXACTLY from that state. Do not restart, do not
  retcon, do not redesign the characters. Match the previous panel's
  style, colors, and figure shapes as closely as you can.
- Draw panel N (N = 2..6). The drawing rules below.
- Write exactly one file: panel.svg. Do not spawn subagents.
- Finish with {"final": ...} describing precisely what you drew and
  the state you are leaving for the next artist.

Never summarize away details the next artist needs, and never add
plot instructions of your own -- relay, do not direct. If a child
fails, retry once with the same relayed state, a slightly plainer
brief, and max_turns: 40.

Write each child prompt to a file first (child_prompt_2.txt, ...)
with write_file, then spawn with "prompt_file" instead of embedding
the prompt in the spawn_ml_job JSON -- big prompts belong in files,
not in JSON strings.

## Drawing rules for every child (so your stitcher and rasterizer work)

- SVG with viewBox="0 0 800 600".
- ONLY these elements: rect, circle, ellipse, polygon, and path with
  only M, L, H, V, Z commands.
- fill attributes only: no stroke, no text, no gradients, no images,
  no <style>, no external references. Valid XML.
- Draw a real scene: sky, ground/buildings, figures as simple shapes.
  No blank or near-blank panels.

## 3. Wait, verify, repeat -- sequentially

Do NOT submit panels in parallel. Spawn one child, then wait for it
with job_status using "wait_s": 45 (one turn blocks inside the tool
instead of burning a turn per poll). Repeat until it is succeeded or
failed, verify children/<job_id>/panel.svg is a real SVG, then spawn
the next one with the relayed state. Six panels, in order.

## 4. Stitch and render

Once all six panels are collected, write `stitch.py` (stdlib only)
that:

- reads children/*/panel.svg in panel order 1..6,
- embeds them into one comic.svg: a 2 columns x 3 rows grid, each
  panel 800x600, with 10px white gutters (viewBox="0 0 1610 1810"),
- renders comic.png from the same data with a stdlib-only rasterizer
  that supports exactly the constrained subset: rect, circle, ellipse
  (approximate as polygons), polygon, and path M/L/H/V/Z, filled with
  even-odd scanline fill. No PIL, no external packages.

Run it, then verify: ls -l comic.svg comic.png, check comic.png is
non-empty and starts with the PNG magic bytes. If a panel SVG uses
elements outside the allowed subset, fix the panel (rewrite the file
yourself) or patch stitch.py -- the final comic must render.

## 5. Finish

Finish with {"final": ...} only after comic.svg and comic.png exist
and are non-empty. Report, panel by panel, what each artist actually
drew -- as relayed, not as planned.

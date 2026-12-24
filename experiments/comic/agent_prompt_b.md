Make a six-panel comic about John Paul II (Karol Wojtyla). You direct six artists, who are other agents. Each one draws a single panel and continues the story from where the previous one left it. You start them one after another, pass the story on, and join the panels into one picture.

You are done when `comic.svg` and `comic.png` exist, you have looked at `comic.png` and it shows all six panels, and you have sent your summary as "final".

## Steps
1. Write the prompt for panel 1 to `panel1_prompt.txt`, using the text in "Prompt for an artist". Start the artist:
   {"tool": "spawn_ml_job", "args": {"name": "panel-1", "prompt_file": "panel1_prompt.txt", "spec": {"model": "glimmer-1.5-720kctx", "max_turns": 25, "allowed_tools": ["write_file", "read_file", "exec", "report_status"]}}}
2. Wait for it with `job_status` until it has succeeded or failed.
3. If it succeeded, get its description of the panel. It is the "summary" line near the start of this result:
   {"tool": "read_trace", "args": {"job_id": "JOB_ID", "format": "text", "overview": true}}
4. Read children/JOB_ID/panel.svg to see the colours and figures, and check that it is an SVG with real shapes. Add a line with the panel number and the job id to `panels.txt`, because the folder names do not show the order.
5. Report status. Then write the prompt for the next panel to its own file, start that artist, and go back to step 2 until six panels are done. Start an artist only after the previous one has finished, because it needs the state that one left.
6. Join and draw the panels as described in "Joining the panels".
7. Look at `comic.png` with `read_image`. Fix what is wrong, and then send the summary: panel by panel, what each artist really drew.

If an artist fails, start it once more with the same story state, simpler wording and "max_turns": 40.

## Prompt for an artist
The artist sees only this prompt, so write out every part in full.

For panel 1:
- You are drawing panel 1 of 6 of a comic about Pope John Paul II (Karol Wojtyla). Invent the opening scene yourself: who is there, where, and what is happening.

For panels 2 to 6:
- You are drawing panel N of 6 of a comic about Pope John Paul II (Karol Wojtyla).
- The previous artist's description, complete and in their words.
- One or two sentences on the previous panel's colours and main figures. Describe them in words, because SVG source is long, full of quotes, and easily breaks the JSON.
- Continue the story from exactly that state. Do not restart it, change what has happened or redesign the characters. Match the style, colours and shapes of the figures.

For every panel:
- The drawing rules below, in full.
- Write one file, panel.svg, in several write_file calls. The first call writes the opening svg tag and the first real shapes. The later ones use "append": true and add a few shapes each. For example:
  {"tool": "write_file", "args": {"path": "panel.svg", "content": "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 800 600\">\n<rect x=\"0\" y=\"0\" width=\"800\" height=\"400\" fill=\"#87CEEB\"/>\n"}}
- End with {"final": "..."} that describes exactly what you drew (people, clothes, place, colours) and the state of the story, so that the next artist can continue from it.

The story belongs to the artists. Pass on what they left, complete, and add no plot, character designs or plans of your own.

## Drawing rules
`stitch.py` can only draw this subset:
- An SVG with viewBox="0 0 800 600" that is valid XML.
- The elements rect, circle, ellipse, polygon, and path with only the commands M, L, H, V and Z.
- Colours only through the fill attribute. No stroke, text, gradients, images, style elements or links to other files.
- A full scene: sky, ground or buildings, and figures made of simple shapes. No empty or nearly empty panels.

## Joining the panels
Write `stitch.py`, using only the Python standard library. It:
- reads the six panel.svg files in the order given in `panels.txt`,
- writes `comic.svg`: 2 columns and 3 rows of 800x600 panels with 10 px white gaps (viewBox="0 0 1610 1810"),
- draws `comic.png` from the same shapes: ellipses and circles as polygons, and every shape filled with an even-odd scanline fill.

Run it with `exec`. Check that both files exist and are not empty, and that `comic.png` starts with the PNG signature. If a panel uses something outside the drawing rules, correct that panel file or extend `stitch.py`.

# toolkit

Standalone scripts for a scanned page: cut it up, check a transcription, build the final web page.

They run on the host as `python -I <script>`, never inside an agent's sandbox. The driver calls some
of them, and the agent's tools `crop`, `validate` and `make_view` call others with the agent's
workspace as the current directory.

| Script | What it does | Called by |
|---|---|---|
| `prep.py` | Straightens the scan and cuts it into views; writes `meta.json` | driver |
| `crop.py` | Cuts details out of the scan at full resolution | tool `crop` |
| `make_view.py` | A second look at an image: black and white, inverted, more contrast | tool `make_view` |
| `validate.py` | Checks a transcription and a promotion log | tool `validate`, driver |
| `apply_resolutions.py` | Applies the answers of the resolve stage | driver |
| `make_views.py` | Draws word boxes and certainty over the scan. Needs OpenCV and SciPy | driver |
| `make_page.py` | Builds the HTML page | driver |
| `trace_timing.py` | Times the tool calls in a JSONL transcript | by hand |

| Imported by the scripts | |
|---|---|
| `prep_image.py` | Contrast, rotation and the position strip |
| `prep_layout.py` | Skew, ink area, text lines, and the types of `meta.json` |
| `text_lines.py` | Finds the written lines |
| `page_render.py`, `page_assets.py` | The HTML parts, and the CSS and JavaScript |
| `transcription.py` | The transcription format as Python types. Only for type checkers |

`schema.json` is the transcription format and `vocabulary.md` a list of words to expect. Both are
copied into each agent's workspace. [`segmenter/`](segmenter/README.md) finds lines and words for
`make_views.py`.

## Before you change something

- `python -I` puts neither this folder nor the current directory on the import path. A script that
  imports a neighbour first adds its own folder to `sys.path`. Imports for types only go under
  `TYPE_CHECKING`.
- Except for `make_views.py` the scripts need at most Pillow and NumPy. `validate.py`,
  `apply_resolutions.py`, `make_page.py` and `trace_timing.py` need only the standard library.
- Agents read what `crop.py`, `validate.py` and `make_view.py` print, and the prompts refer to it.
  Changing the text changes how agents behave.
- `schema.json` and `vocabulary.md` are part of a stage's fingerprint: after a change, finished
  stages run again. This README isn't, and it is copied nowhere.

Tests: `test_cookbook_tools.py`, `test_line_detection.py`, `test_toolkit_page.py`.

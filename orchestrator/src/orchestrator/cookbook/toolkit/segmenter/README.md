# segmenter

Finds the lines and words of a handwritten page, for the overlays that `make_views.py` draws. The
agents don't use it; their line positions come from `../text_lines.py`.

`segment.py` runs the steps in this order:

1. `ink.py` separates ink from paper, on a copy 2000 px wide.
2. `deskew.py` turns the page upright and levels the text.
3. `components.py` finds connected strokes and cuts those that join two lines.
4. `columns.py` splits the page where there is a real gutter.
5. `bands.py` cuts each column into lines.

The boxes are then mapped back to the pixels of the original scan. `words.py` later splits each line
into words.

| File | What it does |
|---|---|
| `segment.py` | The whole pipeline, also as a script that draws the result |
| `ink.py` | Ink mask: blue ballpoint, or a grayscale threshold if that finds too little or too much |
| `deskew.py` | Rotation, and mapping points back through it |
| `components.py` | Connected strokes and the typical line height |
| `columns.py` | Text columns |
| `bands.py` | Lines, the default method |
| `lines.py` | Lines, the older method, for comparison (`--method projection`) |
| `cluster.py` | A third way to build lines, from groups of strokes. Nothing uses it |
| `words.py` | Words within a line |
| `shapes.py` | Shared types. Only for type checkers |

It needs OpenCV and SciPy, which the daemon doesn't have. That is why the driver takes
`--venv-python`. The modules import each other by plain name, as [the toolkit](../README.md)
explains.

To see what it does with a page:

```bash
python -I segment.py scan.png --out-dir /tmp/segments     # lines.json and overlay.jpg
```

#!/usr/bin/env python3
"""Generate a recipe-page HTML from a structured JSON transcription.

Usage:
    python3 -I make_page.py INPUT.json OUTPUT.html

Stdlib only. The output reproduces the design of page1.html:
paper/card palette, Georgia serif, two-column scan + transcription
grid, confidence underlines (green/yellow/red), legend, notes and
comments sections backed by localStorage.

Input format is described by schema.json (as Python types: transcription.py).

TIGHTENED (vs. page1.html): transcription typography/spacing compacted
so a multi-recipe page fits one screen/print page, plus a @media
print stylesheet constraining the scan to one A4 sheet.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

# python -I puts neither this folder nor the CWD on sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from page_assets import CSS, JS_TEMPLATE
from page_render import (
    derive_title,
    esc,
    render_annotations,
    render_footer,
    render_notes,
    render_scan,
    render_section,
    slugify,
)

if TYPE_CHECKING:
    from transcription import Transcription


def build(data: Transcription) -> str:
    """The whole page as HTML."""
    title = derive_title(data)
    page_label = data.get("page_label", "strona 1")
    page_id = data.get("page_id") or slugify(page_label)
    doc_title = f"{title} — {page_label}"

    scan = data.get("scan")
    main_class = "" if scan else ' class="single"'
    scan_html = render_scan(scan) if scan else ""

    recipes = data.get("recipes", [])
    multi = len(recipes) > 1
    trans_parts = [
        '<p class="legend">'
        '<span class="swatch" style="border-bottom-color:#9cc49e"></span> pewne &nbsp;'
        '<span class="swatch" style="border-bottom-color:#e6cf7a"></span> prawdopodobne &nbsp;'
        '<span class="swatch" style="border-bottom-color:#e08a8a"></span> niepewne &nbsp;'
        '<span class="u-sample">podkreślone</span>'
        "</p>"
    ]
    for recipe in recipes:
        if multi and recipe.get("title"):
            trans_parts.append(
                f'<h2 class="recipe-heading">{esc(recipe["title"])}</h2>'
            )
        for section in recipe.get("sections", []):
            trans_parts.append(render_section(section))

    notes_html = render_notes(data)
    annotations_html = render_annotations(data)
    footer_html = render_footer(data)
    js = JS_TEMPLATE.replace("__KEY__", json.dumps(f"{page_id}-state", ensure_ascii=False))

    subtitle = data.get("subtitle", "")
    subtitle_html = f"\n  <p>{esc(subtitle)}</p>" if subtitle else ""

    return f"""<!doctype html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(doc_title)}</title>
<style>
{CSS}
</style>
</head>
<body>
<header>
  <h1>{esc(title)}</h1>{subtitle_html}
</header>
<main{main_class}>
{scan_html}
  <div class="transcription">
{chr(10).join(trans_parts)}
  </div>
</main>
{notes_html}
{annotations_html}
<section class="comments">
  <h2>Uwagi</h2>
  <textarea id="comment-text" placeholder="Napisz uwagę…"></textarea>
  <button id="comment-add">Dodaj uwagę</button>
  <ul id="comment-list"></ul>
</section>
{footer_html}
<script>
{js}
</script>
</body>
</html>
"""


def main(argv: list[str]) -> int:
    """Returns 2 if the arguments are wrong."""
    if len(argv) != 3:
        print(f"usage: {argv[0]} INPUT.json OUTPUT.html", file=sys.stderr)
        return 2
    data: Transcription = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    Path(argv[2]).write_text(build(data), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

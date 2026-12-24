"""HTML fragments of a recipe page: words, lines, scan panel, notes, footer.

make_page.py puts them together. Stdlib only.
"""

from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from transcription import Check, Line, Scan, Section, Status, Transcription, View, Word

CERT_CLASS: dict[Status, str] = {"certain": "cert-high", "uncertain": "cert-medium",
                                  "gave_up": "cert-low"}

ANNOTATION_LABELS = {
    "marginalia": "na marginesie",
    "glyph": "glif",
    "crossed_out": "przekreślone",
    "other": "inne",
}


def esc(text: object) -> str:
    """Escaped for HTML text and attributes."""
    return html.escape(str(text), quote=True)


def slugify(text: str) -> str:
    """Safe as an id; ``page`` if nothing is left of the text."""
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(text).strip().lower()).strip("-")
    return s or "page"


class WordDisplay(NamedTuple):
    """How one word is shown: its text, CSS class and tooltip."""
    text: str
    css_class: str
    title: str


def word_display(word: Word) -> WordDisplay:
    """Raises ``ValueError`` for an unknown status."""
    status = word.get("status", "certain")
    if status not in CERT_CLASS:
        raise ValueError(f"unknown word status: {status!r}")
    if status == "gave_up":
        # page1.html renders every unreadable word as a bare "?".
        return WordDisplay("?", CERT_CLASS[status], "niepewne")
    if status == "uncertain":
        candidates = word.get("candidates") or []
        text = word.get("text") or (candidates[0] if candidates else "?")
        if candidates:
            title = "prawdopodobne: " + " / ".join(candidates)
        else:
            title = "prawdopodobne"
        return WordDisplay(text, CERT_CLASS[status], title)
    return WordDisplay(word.get("text", ""), CERT_CLASS[status], "pewne")


def render_word(word: Word) -> str:
    """One word, underlined in the colour of its certainty."""
    text, cls, title = word_display(word)
    classes = f"w {cls}" + (" u" if word.get("underlined") else "")
    return f'<span class="{classes}" title="{esc(title)}">{esc(text)}</span>'


def render_line(line: Line) -> str:
    """One line, with its translation and note if there are any."""
    words = " ".join(render_word(w) for w in line.get("words", []))
    out = f'<div class="line"><div class="pl">{words}</div>'
    if line.get("en"):
        out += f'<div class="en">{esc(line["en"])}</div>'
    if line.get("note"):
        out += f'<div class="note">{esc(line["note"])}</div>'
    return out + "</div>"


def render_section(section: Section) -> str:
    """A heading and its lines."""
    parts = [f"<h2>{esc(section.get('heading', ''))}</h2>"]
    for line in section.get("lines", []):
        parts.append(render_line(line))
    return "\n".join(parts)


def plain_words(section: Section) -> str:
    """The section's words as plain text, for titles."""
    out: list[str] = []
    for line in section.get("lines", []):
        for w in line.get("words", []):
            out.append(word_display(w).text)
    return " ".join(out)


def derive_title(data: Transcription) -> str:
    """The page's own title, else what is written under the heading "Tytuł"."""
    if data.get("title"):
        return data["title"]
    for recipe in data.get("recipes", []):
        for section in recipe.get("sections", []):
            if section.get("heading") == "Tytuł":
                t = plain_words(section)
                if t:
                    return t
    return "Przepis"


def default_views(src: str) -> list[View]:
    """The scan and the two overlays that make_views.py writes next to it."""
    stem, dot, ext = src.rpartition(".")
    if not dot:
        stem, ext = src, ""
        dot = ""
    return [
        {"label": "Strona", "src": src},
        {"label": "Ramki", "src": stem + "_boxes" + dot + ext},
        {"label": "Pewność", "src": stem + "_certainty" + dot + ext},
    ]


def render_scan(scan: Scan) -> str:
    """The left column: the image, buttons to switch it, and checkboxes."""
    src = scan.get("src", "")
    alt = scan.get("alt", "Handwritten recipe page")
    views = scan.get("views") or default_views(src)
    active_idx = next((i for i, v in enumerate(views) if v.get("active")), 0)
    checks: list[Check] = scan.get("checks") or [
        {"id": "check-sprawdzone", "label": "sprawdzone"},
        {"id": "check-ugotowane", "label": "ugotowane"},
    ]
    parts = ['<div class="scan-wrap">', '<div class="checks">']
    for c in checks:
        parts.append(
            f'<label><input type="checkbox" id="{esc(c.get("id", ""))}"> '
            f'{esc(c.get("label", ""))}</label>'
        )
    parts.append("</div>")
    parts.append(f'<img id="scan" src="{esc(src)}" alt="{esc(alt)}">')
    parts.append('<div class="views">')
    for i, v in enumerate(views):
        active = ' class="active"' if i == active_idx else ""
        parts.append(
            f'<button data-view="{esc(v.get("src", ""))}"{active}>'
            f'{esc(v.get("label", ""))}</button>'
        )
    parts.append("</div></div>")
    return "\n    ".join(parts)


def render_notes(data: Transcription) -> str:
    """Empty if the page has no notes."""
    notes = data.get("notes") or []
    if not notes:
        return ""
    heading = data.get("notes_title", "Uwagi językowe · polszczyzna ok. lat 50.")
    items = "\n    ".join(f"<li>{esc(n)}</li>" for n in notes)
    return (
        '<section class="notes-section">\n'
        f"  <h2>{esc(heading)}</h2>\n"
        f"  <ul>\n    {items}\n  </ul>\n</section>"
    )


def render_annotations(data: Transcription) -> str:
    """Marks that aren't part of the recipe. Empty if there are none."""
    annotations = data.get("annotations") or []
    if not annotations:
        return ""
    heading = data.get("annotations_title", "Uwagi i glify na marginesie")
    items: list[str] = []
    for a in annotations:
        kind = a.get("kind", "other")
        label = ANNOTATION_LABELS.get(kind, kind)
        item = f"<li><b>{esc(label)}</b>: {esc(a.get('text', ''))}"
        if a.get("description"):
            item += f" — {esc(a['description'])}"
        items.append(item + "</li>")
    body = "\n    ".join(items)
    return (
        '<section class="notes-section">\n'
        f"  <h2>{esc(heading)}</h2>\n"
        f"  <ul>\n    {body}\n  </ul>\n</section>"
    )


def render_footer(data: Transcription) -> str:
    """``footer`` may be a plain text or an object. Empty if there is none."""
    footer = data.get("footer")
    if not footer:
        return ""
    if isinstance(footer, str):
        return f"<footer>{esc(footer)}</footer>"
    parts = []
    if footer.get("source"):
        parts.append(f"Źródło: <code>{esc(footer['source'])}</code>")
    if footer.get("text"):
        parts.append(esc(footer["text"]))
    if not parts:
        return ""
    return "<footer>\n  " + " ".join(parts) + "\n</footer>"

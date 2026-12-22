#!/usr/bin/env python3
"""Generate a recipe-page HTML from a structured JSON transcription.

Usage:
    python3 -I tools/make_page.py INPUT.json OUTPUT.html

Stdlib only. The output reproduces the design of page1.html:
paper/card palette, Georgia serif, two-column scan + transcription
grid, confidence underlines (green/yellow/red), legend, notes and
comments sections backed by localStorage.

Input format is described by tools/schema.json.

TIGHTENED (vs. page1.html): transcription typography/spacing compacted
so a multi-recipe page fits one screen/print page, plus a @media
print stylesheet constraining the scan to one A4 sheet.
"""
import html
import json
import re
import sys
from pathlib import Path

CERT_CLASS = {"certain": "cert-high", "uncertain": "cert-medium", "gave_up": "cert-low"}

# CSS copied from page1.html, with three additions marked
# "ADDED": underline support (.w.u, .legend .u-sample), multi-recipe
# headings (.recipe-heading), and single-column mode (main.single),
# plus a TIGHTENED pass: smaller transcription type, tighter spacing,
# and a print stylesheet fitting one A4 page.
CSS = r"""  :root { --paper:#f6f1e6; --card:#fdfbf6; --ink:#26221c; --muted:#6f675a; --line:#ddd3bd; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--paper); color:var(--ink); font-family:Georgia, 'Times New Roman', serif; }
  header { padding:0.7rem 1.1rem 0.4rem; }
  header h1 { margin:0; font-size:1.45rem; font-weight:normal; }
  header p { margin:0.2rem 0 0; color:var(--muted); font-size:0.88rem; }
  main { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:1.1rem; padding:0.8rem 1.1rem 1.2rem; align-items:start; }
  @media (max-width: 860px) { main { grid-template-columns:1fr; } }
  .scan-wrap { position:relative; background:var(--card); border:1px solid var(--line); padding:0.45rem; }
  .scan-wrap img { display:block; width:100%; height:auto; }
  .checks { position:absolute; top:0.7rem; right:0.7rem; background:rgba(253,251,246,.92); border:1px solid var(--line); padding:0.35rem 0.5rem; font-size:0.85rem; line-height:1.45; }
  .checks label { display:block; cursor:pointer; }
  .views { display:flex; gap:0.4rem; padding:0.4rem 0.4rem 0.1rem; }
  .views button { font-family:inherit; font-size:0.82rem; background:transparent; border:1px solid var(--line); padding:0.22rem 0.55rem; cursor:pointer; color:var(--ink); }
  .views button.active { background:var(--ink); color:var(--paper); border-color:var(--ink); }
  .transcription { background:var(--card); border:1px solid var(--line); padding:0.8rem 1rem; }
  .transcription h2 { font-size:1rem; font-weight:normal; border-bottom:1px solid var(--line); padding-bottom:0.2rem; margin:0.85rem 0 0.45rem; }
  .transcription h2:first-child { margin-top:0; }
  .line { margin-bottom:0.4rem; }
  .pl { font-size:1rem; line-height:1.35; }
  .en { color:var(--muted); font-size:0.88rem; margin-top:0.1rem; }
  .note { color:#a33b3b; font-size:0.8rem; }
  .w { border-bottom:2px solid transparent; }
  .cert-high { border-bottom-color:#9cc49e; }
  .cert-medium { border-bottom-color:#e6cf7a; }
  .cert-low { border-bottom-color:#e08a8a; }
  .legend { font-size:0.8rem; color:var(--muted); margin-bottom:0.35rem; }
  .swatch { display:inline-block; width:0.8em; border-bottom:2px solid; vertical-align:baseline; }
  .notes-section { background:var(--card); border:1px solid var(--line); padding:0.7rem 0.9rem; margin:0 1.1rem 0.9rem; }
  .notes-section h2 { font-size:1rem; font-weight:normal; margin:0 0 0.35rem; }
  .notes-section ul { margin:0; padding-left:1.2rem; line-height:1.45; font-size:0.92rem; }
  .comments { background:var(--card); border:1px solid var(--line); padding:0.7rem 0.9rem; margin:0 1.1rem 1.2rem; }
  .comments h2 { font-size:1rem; font-weight:normal; margin:0 0 0.35rem; }
  .comments textarea { width:100%; min-height:3.5rem; font-family:inherit; font-size:0.95rem; padding:0.5rem; border:1px solid var(--line); background:#fff; resize:vertical; }
  .comments button { font-family:inherit; font-size:0.88rem; margin-top:0.4rem; padding:0.35rem 0.9rem; border:1px solid var(--ink); background:transparent; cursor:pointer; }
  #comment-list { list-style:none; padding:0; margin:0.7rem 0 0; }
  #comment-list li { border-top:1px solid var(--line); padding:0.35rem 0; font-size:0.92rem; }
  #comment-list .when { color:var(--muted); font-size:0.8rem; margin-left:0.5rem; }
  footer { padding:0 1.1rem 1.2rem; color:var(--muted); font-size:0.8rem; }
  /* ADDED: grandma's underlining (not present in page1.html). */
  .w.u { text-decoration:underline; text-underline-offset:0.18em; }
  .legend .u-sample { text-decoration:underline; text-underline-offset:0.18em; }
  /* ADDED: heading separating recipes on a multi-recipe scan. */
  .recipe-heading { font-size:1.12rem; margin:1rem 0 0.45rem; border-bottom:2px solid var(--line); padding-bottom:0.2rem; }
  .recipe-heading:first-child { margin-top:0; }
  /* ADDED: single-column mode when there is no scan image. */
  main.single { grid-template-columns:1fr; }
  /* TIGHTENED print: fit the whole page (scan + transcription) on one A4 sheet. */
  @page { margin: 10mm; }
  @media print {
    body { background:#fff; }
    header { padding:0.3rem 0.4rem 0.15rem; }
    header h1 { font-size:1.2rem; }
    header p { font-size:0.8rem; }
    main { grid-template-columns:36% 1fr; gap:0.6rem; padding:0.3rem 0.4rem; }
    .scan-wrap { padding:0.3rem; }
    .scan-wrap img { width:auto; max-width:100%; max-height:225mm; }
    .checks, .views, .comments { display:none; }
    .transcription { padding:0.55rem 0.7rem; }
    .pl { font-size:0.92rem; line-height:1.3; }
    .line { margin-bottom:0.3rem; }
    .transcription h2 { margin:0.6rem 0 0.3rem; }
    .recipe-heading { margin:0.7rem 0 0.3rem; }
    .notes-section { margin:0.4rem 0.4rem; padding:0.55rem 0.7rem; }
    footer { padding:0 0.4rem 0.3rem; }
  }
"""

JS_TEMPLATE = r"""  const KEY = __KEY__;
  const state = JSON.parse(localStorage.getItem(KEY) || '{"sprawdzone":false,"ugotowane":false,"comments":[]}');
  const save = () => localStorage.setItem(KEY, JSON.stringify(state));
  const renderComments = () => {
    const ul = document.getElementById('comment-list');
    ul.innerHTML = state.comments.map(c =>
      `<li>${c.text.replace(/</g,'&lt;')} <span class="when">${c.when}</span></li>`).join('');
  };
  document.getElementById('check-sprawdzone').checked = state.sprawdzone;
  document.getElementById('check-ugotowane').checked = state.ugotowane;
  document.getElementById('check-sprawdzone').addEventListener('change', e => { state.sprawdzone = e.target.checked; save(); });
  document.getElementById('check-ugotowane').addEventListener('change', e => { state.ugotowane = e.target.checked; save(); });
  document.querySelectorAll('.views button').forEach(b => b.addEventListener('click', () => {
    document.querySelectorAll('.views button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    document.getElementById('scan').src = b.dataset.view;
  }));
  document.getElementById('comment-add').addEventListener('click', () => {
    const ta = document.getElementById('comment-text');
    const text = ta.value.trim();
    if (!text) return;
    state.comments.push({ text, when: new Date().toLocaleString('pl-PL') });
    ta.value = ''; save(); renderComments();
  });
  renderComments();"""

ANNOTATION_LABELS = {
    "marginalia": "na marginesie",
    "glyph": "glif",
    "crossed_out": "przekreślone",
    "other": "inne",
}


def esc(text):
    return html.escape(str(text), quote=True)


def slugify(text):
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(text).strip().lower()).strip("-")
    return s or "page"


def word_display(word):
    """Return (display_text, css_class, title_attr) for one word dict."""
    status = word.get("status", "certain")
    if status not in CERT_CLASS:
        raise ValueError(f"unknown word status: {status!r}")
    if status == "gave_up":
        # page1.html renders every unreadable word as a bare "?".
        return "?", CERT_CLASS[status], "niepewne"
    if status == "uncertain":
        candidates = word.get("candidates") or []
        text = word.get("text") or (candidates[0] if candidates else "?")
        if candidates:
            title = "prawdopodobne: " + " / ".join(candidates)
        else:
            title = "prawdopodobne"
        return text, CERT_CLASS[status], title
    return word.get("text", ""), CERT_CLASS[status], "pewne"


def render_word(word):
    text, cls, title = word_display(word)
    classes = f"w {cls}" + (" u" if word.get("underlined") else "")
    return f'<span class="{classes}" title="{esc(title)}">{esc(text)}</span>'


def render_line(line):
    words = " ".join(render_word(w) for w in line.get("words", []))
    out = f'<div class="line"><div class="pl">{words}</div>'
    if line.get("en"):
        out += f'<div class="en">{esc(line["en"])}</div>'
    if line.get("note"):
        out += f'<div class="note">{esc(line["note"])}</div>'
    return out + "</div>"


def render_section(section):
    parts = [f"<h2>{esc(section.get('heading', ''))}</h2>"]
    for line in section.get("lines", []):
        parts.append(render_line(line))
    return "\n".join(parts)


def plain_words(section):
    out = []
    for line in section.get("lines", []):
        for w in line.get("words", []):
            text, _, _ = word_display(w)
            out.append(text)
    return " ".join(out)


def derive_title(data):
    if data.get("title"):
        return data["title"]
    for recipe in data.get("recipes", []):
        for section in recipe.get("sections", []):
            if section.get("heading") == "Tytuł":
                t = plain_words(section)
                if t:
                    return t
    return "Przepis"


def default_views(src):
    stem, dot, ext = src.rpartition(".")
    if not dot:
        stem, ext = src, ""
        dot = ""
    return [
        {"label": "Strona", "src": src},
        {"label": "Ramki", "src": stem + "_boxes" + dot + ext},
        {"label": "Pewność", "src": stem + "_certainty" + dot + ext},
    ]


def render_scan(scan):
    src = scan.get("src", "")
    alt = scan.get("alt", "Handwritten recipe page")
    views = scan.get("views") or default_views(src)
    active_idx = next((i for i, v in enumerate(views) if v.get("active")), 0)
    checks = scan.get("checks") or [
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


def render_notes(data):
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


def render_annotations(data):
    annotations = data.get("annotations") or []
    if not annotations:
        return ""
    heading = data.get("annotations_title", "Uwagi i glify na marginesie")
    items = []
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


def render_footer(data):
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


def build(data):
    title = derive_title(data)
    page_label = data.get("page_label", "strona 1")
    page_id = data.get("page_id") or slugify(page_label)
    doc_title = f"{title} — {page_label}"

    main_class = "" if data.get("scan") else ' class="single"'
    scan_html = render_scan(data["scan"]) if data.get("scan") else ""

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


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} INPUT.json OUTPUT.html", file=sys.stderr)
        return 2
    data = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    Path(argv[2]).write_text(build(data), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

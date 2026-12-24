"""make_page.py must work the way the driver runs it: ``python -I`` from any folder."""

import json
import subprocess
import sys
from pathlib import Path

from orchestrator.cookbook.staging import toolkit_dir

PAGE = {
    "page_label": "strona 7",
    "scan": {"src": "page7.jpg"},
    "footer": {"source": "page7.png"},
    "recipes": [{"sections": [{"heading": "Tytuł", "lines": [{"words": [
        {"text": "Pączki", "status": "certain", "underlined": True},
        {"text": "z", "status": "uncertain", "candidates": ["z", "ż", "ze"]},
        {"text": "<x>", "status": "gave_up"},
    ]}]}]}],
}


def test_make_page_runs_isolated_and_renders_every_part(tmp_path: Path) -> None:
    (tmp_path / "page.json").write_text(json.dumps(PAGE), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-I", str(toolkit_dir() / "make_page.py"), "page.json", "page.html"],
        cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    html = (tmp_path / "page.html").read_text(encoding="utf-8")
    assert "<title>Pączki z ? — strona 7</title>" in html
    assert '<span class="w cert-high u" title="pewne">Pączki</span>' in html
    assert 'title="prawdopodobne: z / ż / ze">z</span>' in html
    assert 'data-view="page7_boxes.jpg"' in html
    assert "<code>page7.png</code>" in html
    assert "--paper:#f6f1e6" in html and '"strona-7-state"' in html  # stylesheet and script

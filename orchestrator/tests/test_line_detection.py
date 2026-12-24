"""prep.py on tilted and level pages: one entry in ``lines`` per written line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PIL")
pytest.importorskip("numpy")

from PIL import Image, ImageDraw, ImageStat

from orchestrator import JobStore
from orchestrator.cookbook import synthetic
from orchestrator.cookbook.config import DriverConfig
from orchestrator.cookbook.host_steps import run_prep


def prep(tmp_path: Path, scan: Path) -> dict[str, Any]:
    return run_prep(DriverConfig(store=JobStore(tmp_path / "jobs.db")), scan, tmp_path / "work")


@pytest.mark.parametrize("variant", [1, 2])
@pytest.mark.parametrize("tilt", [-2.0, 0.0, 1.2])
def test_one_entry_per_written_line(tmp_path: Path, variant: int, tilt: float) -> None:
    scan = synthetic.make_synthetic_scan(tmp_path / "synth.png", variant, tilt)
    meta = prep(tmp_path, scan)
    assert meta["deskew_deg"] == pytest.approx(-tilt, abs=0.13)  # turns it back, not further
    written, found = synthetic.line_rows(variant), meta["lines"]
    assert len(written) == 12  # three headings and nine lines of text
    assert len(found) == len(written)
    for (top, bottom), line in zip(written, found):
        assert line["y0"] <= top + 5 and line["y1"] >= bottom - 5, (top, bottom, line)


def test_the_corners_of_a_tilted_page_look_like_paper(tmp_path: Path) -> None:
    prep(tmp_path, synthetic.make_synthetic_scan(tmp_path / "synth.png", tilt=2.0))
    with Image.open(tmp_path / "work" / "page.jpg") as page:
        gray = page.convert("L")
    corner = gray.crop((gray.width - 40, 0, gray.width, 40))
    assert ImageStat.Stat(corner).extrema[0][0] > 200


@pytest.mark.parametrize("pitch", [40, 110])
def test_close_lines_and_a_nearly_empty_page(tmp_path: Path, pitch: int) -> None:
    """At 40 px the descenders reach into the next line. The page has under 1% ink."""
    rows = ["mąki wrocławskiej 500 g", "cukru 250 g", "-u-", "drożdży 50 g i żółtka", "sól",
            "masła 1/2 kostki", "Zrobić zaczyn z drożdży", "Wyrobić", "g"]
    page = Image.new("RGB", (1600, 2200), synthetic.PAPER)
    draw = ImageDraw.Draw(page)
    for i in range(20):  # smudges only slightly darker than the paper
        draw.ellipse([80 + i * 70, 100 + i * 100, 140 + i * 70, 118 + i * 100], fill=(238, 232, 210))
    for i, text in enumerate(rows):
        draw.text((180, 140 + i * pitch), text, fill=synthetic.INK, font=synthetic._font(38))
    page.save(tmp_path / "close.png")
    assert len(prep(tmp_path, tmp_path / "close.png")["lines"]) == len(rows)


def test_a_crop_shows_the_same_page_as_prep(tmp_path: Path) -> None:
    """crop.py turns the scan itself, so it has to turn it the same way."""
    import subprocess
    import sys

    from orchestrator.cookbook.staging import toolkit_dir

    scan = synthetic.make_synthetic_scan(tmp_path / "synth.png")
    work = tmp_path / "work" / "synth"
    meta = run_prep(DriverConfig(store=JobStore(tmp_path / "jobs.db")), scan, work)
    subprocess.run([sys.executable, "-I", str(toolkit_dir() / "crop.py"), str(scan), "--line", "4",
                    "--pad", "8", "--name", "l", "--out-dir", str(tmp_path / "crops")],
                   cwd=tmp_path, check=True, capture_output=True)
    with Image.open(tmp_path / "crops" / "l.jpg") as crop:
        gray = crop.convert("L")
    line = meta["lines"][4]
    assert gray.size == (line["x1"] - line["x0"] + 16, line["y1"] - line["y0"] + 16)
    # A level line that was cut out where it is has paper all around it.
    edges = [gray.crop((0, 0, gray.width, 3)), gray.crop((0, gray.height - 3, gray.width, gray.height))]
    assert all(ImageStat.Stat(edge).extrema[0][0] > 150 for edge in edges)
    assert json.loads((tmp_path / "crops" / "manifest.json").read_text())[0]["deskew_deg"] == -1.25

"""The deterministic steps of the pipeline: toolkit scripts, run on the host.

``python -I`` keeps a script from importing anything planted in the folders it works on.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import DriverConfig, StageFailed


def run_checked(cmd: list[str], *, what: str) -> None:
    """Run a script. Raises ``StageFailed`` with its output if it exits non-zero."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise StageFailed(
            f"{what} failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}")


def run_prep(cfg: DriverConfig, scan: Path, work_dir: Path) -> dict[str, Any]:
    """Cut the scan into band views for the agents. Returns the page geometry (``meta.json``)."""
    # A page of the same name may have left more bands here than this one has.
    shutil.rmtree(work_dir / "bands_view", ignore_errors=True)
    run_checked(
        [cfg.python, "-I", str(cfg.toolkit / "prep.py"), str(scan),
         "--work-width", "2200", "--band-height", "1300",
         "--band-overlap", "200", "--band-display-width", "3500",
         "--outdir", str(work_dir)],
        what=f"prep {scan.name}")
    meta: dict[str, Any] = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    return meta


def run_build(cfg: DriverConfig, scan: Path, final_json: Path,
              work_dir: Path) -> Path:
    """Deterministic build: validate -> overlays -> strip -> HTML.

    Runs the toolkit scripts with explicit paths, so any folder layout works.
    """
    stem = scan.stem
    pages = cfg.pages_dir
    pages.mkdir(parents=True, exist_ok=True)
    run_checked([cfg.python, "-I", str(cfg.toolkit / "validate.py"),
                 str(final_json)], what="build validate")
    run_checked([cfg.venv_python or cfg.python, "-I",
                 str(cfg.toolkit / "make_views.py"), str(scan),
                 str(final_json), "--out-dir", str(pages)],
                what="build make_views (needs a venv with cv2/scipy)")
    run_checked([cfg.python, "-I", "-c",
                 "from PIL import Image\n"
                 f"im = Image.open({str(work_dir / 'page.jpg')!r})\n"
                 f"im.crop((16, 0, im.width, im.height)).save("
                 f"{str(pages / (stem + '.jpg'))!r}, quality=90)\n"],
                what="build strip position strip")
    html = pages / f"{stem}.html"
    run_checked([cfg.python, "-I", str(cfg.toolkit / "make_page.py"),
                 str(final_json), str(html)], what="build make_page")
    return html

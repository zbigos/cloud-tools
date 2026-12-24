"""Synthetic test scans: small Polish recipe pages, rendered with PIL.

Real scans are 70-143 MP; a synthetic page at 1600x2200 exercises the
same prep/crop/vision/validate path in seconds. Printed (not
handwritten) text, so expect high certain rates -- the point is
plumbing: prompts, tools, stage plumbing, and the build.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL.Image import Image
    from PIL.ImageFont import FreeTypeFont

# PIL is imported lazily inside the functions so the module (and
# the test suite) imports without it; the generator itself needs it.

INK = (38, 30, 24)
PAPER = (246, 240, 222)
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def _font(size: int, bold: bool = False) -> FreeTypeFont:
    from PIL import ImageFont

    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


# (text, underline?) per line, per section.
_VARIANTS: dict[int, list[tuple[str, list[list[tuple[str, bool]]]]]] = {
    1: [
        ("Tytuł", [[("Pączki:", True)]]),
        ("Składniki", [
            [("mąki", False), ("wrocławskej", False), ("500", False), ("g", False)],
            [("cukru", False), ("250", False), ("g", False)],
            [("drożdży", False), ("50", False), ("g", False)],
            [("mleka", False), ("1/2", False), ("szkl.", True)],
            [("masła", False), ("-u-", False), ("50", False), ("g", False)],
        ]),
        ("Przygotowanie", [
            [("Zrobić", False), ("zaczyn", False), ("z", False), ("drożdży", False), ("i", False), ("mleka", False), (".", False)],
            [("Wszystko", False), ("dobrze", True), ("wyrobić", False), (".", False)],
            [("Odstawić", False), ("do", False), ("wschodzenia", False), (".", False)],
        ]),
    ],
    2: [
        ("Tytuł", [[("Faworki:", True)]]),
        ("Składniki", [
            [("mąki", False), ("pszennej", False), ("400", False), ("g", False)],
            [("cukru", False), ("puder", False), ("100", False), ("g", False)],
            [("żółtek", False), ("4", False), ("szt.", False)],
            [("spirytusu", False), ("1", False), ("łyżeczka", False)],
            [("oleju", False), ("do", False), ("smażenia", False)],
        ]),
        ("Przygotowanie", [
            [("Utrzeć", False), ("żółtka", False), ("z", False), ("cukrem", False), (".", False)],
            [("Dodać", False), ("mąkę", False), ("i", False), ("spirytus", False), (".", False)],
            [("Smażyć", False), ("na", False), ("rumiano", False), (".", False)],
        ]),
    ],
}


def _draw_page(variant: int) -> tuple[Image, list[tuple[int, int]]]:
    """The level page, and the first and last row of ink of every printed line."""
    from PIL import Image, ImageDraw

    if variant not in _VARIANTS:
        raise ValueError(f"unknown synthetic variant {variant}")
    width, height = 1600, 2200
    img = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(img)
    # faint paper noise: a few light smudges
    for i in range(24):
        left = (i * 173) % (width - 200) + 80
        top = (i * 331) % (height - 200) + 80
        draw.ellipse([left, top, left + 60, top + 18], fill=(238, 232, 210))
    y = 140
    rows: list[tuple[int, int]] = []
    for heading, lines in _VARIANTS[variant]:
        font = _font(44, bold=True)
        draw.text((180, y), heading, fill=INK, font=font)
        box = draw.textbbox((180, y), heading, font=font)
        rows.append((int(box[1]), int(box[3])))
        y += 70
        font = _font(38)
        for words in lines:
            x = 180.0
            for text, underline in words:
                draw.text((x, y), text, fill=INK, font=font)
                tw = draw.textlength(text, font=font)
                if underline:
                    draw.line([x, y + 46, x + tw, y + 46], fill=INK, width=3)
                x += tw + 26
            box = draw.textbbox((180, y), " ".join(text for text, _ in words), font=font)
            underlined = any(underline for _, underline in words)
            rows.append((int(box[1]), y + 47 if underlined else int(box[3])))
            y += 64
        y += 36
    return img, rows


def make_synthetic_scan(path: Path, variant: int = 1, tilt: float = 1.2) -> Path:
    """Render a synthetic recipe page PNG at ``path``; return the path.

    ``tilt`` is in degrees, counter-clockwise. Real scans are never quite level.
    """
    from PIL import Image

    img, _ = _draw_page(variant)
    if tilt:
        img = img.rotate(tilt, resample=Image.Resampling.BICUBIC, fillcolor=PAPER)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def line_rows(variant: int = 1) -> list[tuple[int, int]]:
    """First and last row of every printed line, headings included, on the level page."""
    return _draw_page(variant)[1]


def truth(variant: int = 1) -> dict[str, Any]:
    """The text of a synthetic page, as a perfect transcription would have it."""
    return {"recipes": [{"sections": [
        {"heading": heading, "lines": [
            {"words": [{"text": text, "status": "certain", "underlined": underlined}
                       for text, underlined in words]}
            for words in lines]}
        for heading, lines in _VARIANTS[variant]]}]}


def write_truth(scan: Path, variant: int = 1) -> Path:
    """Write the text of a synthetic scan next to it, for ``compare --truth``."""
    path = scan.with_suffix(".truth.json")
    path.write_text(json.dumps(truth(variant), ensure_ascii=False, indent=1), encoding="utf-8")
    return path

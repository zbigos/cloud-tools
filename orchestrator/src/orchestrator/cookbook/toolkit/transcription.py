"""Shape of a page transcription: ``schema.json`` as Python types.

Only type checkers need this module: the scripts import it under
``TYPE_CHECKING``, so they still run with nothing but the stdlib. The
types describe a *valid* file. validate.py is what checks a real one.
"""

from typing import Literal, NotRequired, TypedDict

Status = Literal["certain", "uncertain", "gave_up"]


class Word(TypedDict):
    """``candidates`` are the possible readings of an uncertain word, best first."""

    text: str
    status: Status
    candidates: NotRequired[list[str]]
    underlined: NotRequired[bool]


class Line(TypedDict):
    """``en`` is the translation of the line."""

    words: list[Word]
    en: NotRequired[str]
    note: NotRequired[str]


class Section(TypedDict):
    """One part of a recipe, such as its title or its ingredients."""

    heading: str
    lines: list[Line]


class Recipe(TypedDict):
    """One recipe. A page can hold several."""

    title: NotRequired[str]
    sections: list[Section]


class View(TypedDict):
    """Button under the scan that swaps the shown image."""
    label: str
    src: str
    active: NotRequired[bool]


class Check(TypedDict):
    """Checkbox laid over the scan."""
    id: str
    label: str


class Scan(TypedDict, total=False):
    """The scan panel of the page. ``src`` also names the overlay images."""

    src: str
    alt: str
    views: list[View]
    checks: list[Check]


class Annotation(TypedDict):
    """Something on the page that isn't recipe text."""

    text: str
    kind: NotRequired[Literal["marginalia", "glyph", "crossed_out", "other"]]
    description: NotRequired[str]


class Footer(TypedDict, total=False):
    """Where the scan came from, and anything else to say."""

    source: str
    text: str


class Transcription(TypedDict):
    """The whole file. Only ``recipes`` is required."""

    recipes: list[Recipe]
    title: NotRequired[str]
    subtitle: NotRequired[str]
    page_label: NotRequired[str]
    page_id: NotRequired[str]
    scan: NotRequired[Scan | None]
    notes: NotRequired[list[str]]
    notes_title: NotRequired[str]
    annotations: NotRequired[list[Annotation]]
    annotations_title: NotRequired[str]
    footer: NotRequired[Footer | str | None]

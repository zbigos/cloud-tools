"""Shape of a page transcription: ``schema.json`` as Python types.

Only type checkers need this module: the scripts import it under
``TYPE_CHECKING``, so they still run with nothing but the stdlib. The
types describe a *valid* file. validate.py is what checks a real one.
"""

from typing import Literal, NotRequired, TypedDict

Status = Literal["certain", "uncertain", "gave_up"]


class Word(TypedDict):
    text: str
    status: Status
    candidates: NotRequired[list[str]]
    underlined: NotRequired[bool]


class Line(TypedDict):
    words: list[Word]
    en: NotRequired[str]
    note: NotRequired[str]


class Section(TypedDict):
    heading: str
    lines: list[Line]


class Recipe(TypedDict):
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
    src: str
    alt: str
    views: list[View]
    checks: list[Check]


class Annotation(TypedDict):
    text: str
    kind: NotRequired[Literal["marginalia", "glyph", "crossed_out", "other"]]
    description: NotRequired[str]


class Footer(TypedDict, total=False):
    source: str
    text: str


class Transcription(TypedDict):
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

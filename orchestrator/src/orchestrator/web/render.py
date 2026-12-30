"""Minimal ``{{ placeholder }}`` templates from ``templates/*.html``.

Deliberately not Jinja: the orchestrator is stdlib-only, and the UI needs
nothing more than substitution. Values are escaped by the caller before
they are passed in (see ``formatting._esc``); this module does no escaping.
"""

from __future__ import annotations

import re
from functools import lru_cache
from importlib import resources
from typing import Mapping

_PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")


@lru_cache(maxsize=None)
def load(name: str) -> str:
    """A file from ``templates/``, as it is."""
    return resources.files("orchestrator.web").joinpath("templates", name).read_text(encoding="utf-8")


def render(name: str, context: Mapping[str, object]) -> str:
    """Render ``templates/<name>`` with ``context`` substituted in."""
    return _PLACEHOLDER.sub(lambda m: str(context.get(m.group(1), "")), load(name))

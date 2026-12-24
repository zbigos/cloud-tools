"""Hand the crops behind a promotion log from the transcriber to the validator.

Every job has its own workspace, so the validator would find neither the crops
that the log cites nor their manifest entries. This copies both to a host
directory. The driver then stages them at the paths the log uses. What the
check on them means is explained in ``agent_review.py``.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Collection
from pathlib import Path
from typing import Any

from ..paths import resolve_guest


def _load_list(path: Path) -> list[dict[str, Any]]:
    """The objects in a JSON list; nothing if the file is missing or broken."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(data, dict):
        data = data.get("promotions")
    return [entry for entry in data if isinstance(entry, dict)] if isinstance(data, list) else []


def collect_cited_crops(workspace: Path, promotions: Path, dest: Path,
                        reserved: Collection[str] = ()) -> dict[str, Path]:
    """Copy the cited crops of a finished job to ``dest`` (which is replaced).

    Returns workspace path -> host file, as the ``inputs`` of a stage job.
    Only files the crop tool made are copied: those in the ``manifest.json``
    next to them. The rest is left out, and the validator's check reports it.
    ``reserved`` names are left out too: a log must not replace prepared files.
    """
    shutil.rmtree(dest, ignore_errors=True)
    inputs: dict[str, Path] = {}
    manifests: dict[Path, list[dict[str, Any]]] = {}
    for entry in _load_list(promotions):
        try:
            source, name = resolve_guest(workspace, entry.get("crop"))
        except ValueError:
            continue
        listed = [e for e in _load_list(source.parent / "manifest.json")
                  if e.get("file") == source.name]
        if name in inputs or name in reserved or source.suffix != ".jpg":
            continue
        if not listed or not source.is_file():
            continue
        inputs[name] = dest / name
        inputs[name].parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, inputs[name])
        manifests.setdefault(Path(name).parent, []).extend(listed)
    for folder, entries in manifests.items():
        name = str(folder / "manifest.json")
        inputs[name] = dest / name
        inputs[name].write_text(json.dumps(entries, indent=1), encoding="utf-8")
    return inputs

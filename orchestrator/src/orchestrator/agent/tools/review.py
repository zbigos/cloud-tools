"""Host-side checks of a transcription and its promotion log.

A promotion log lists the words an agent first doubted and then settled, each
with the crop that settled it. :func:`crosscheck_promotions` asks two things
about every cited crop:

- the ``crop`` tool made it, so it is in a crop manifest;
- *the agent that runs the check* has opened it with ``read_image``.

For the transcriber this means "you looked at what you cite". The validator
checks a log somebody else wrote. The driver puts the cited crops and their
manifest entries into its workspace (``cookbook/evidence.py``), so for the
validator it means "the evidence exists, and you looked at it too". The
transcriber's reads never count for the validator: until it has opened every
cited crop, its ``validate`` says which ones are left.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path
from typing import Any

from ...paths import resolve_guest
from .context import ToolContext

# validate.py has the same list; it runs on its own and cannot import this one.
PROMOTION_KEYS = ("recipe", "section", "line", "word_index", "text", "reason", "crop")


def crosscheck_promotions(workspace: Path, transcription: Path, log: Path,
                          opened: Collection[str]) -> dict[str, Any]:
    """Check a promotion log. ``opened`` names the images this agent has read."""
    try:
        entries = json.loads(log.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"checked": 0, "problems": [f"promotions file unreadable: {e}"]}
    if isinstance(entries, dict):
        entries = entries.get("promotions")
    if not isinstance(entries, list):
        return {"checked": 0, "problems": ['promotions must be a list or {"promotions": [...]}']}
    try:
        data = json.loads(transcription.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"checked": 0, "problems": [f"transcription unreadable: {e}"]}
    made = _manifest_files(workspace)
    problems = [f"entry {i}: {problem}" for i, entry in enumerate(entries)
                for problem in _entry_problems(entry, data, workspace, made, opened)]
    if problems:
        problems.append(f"every entry needs these keys: {', '.join(PROMOTION_KEYS)}. The first four "
                        "are positions in the transcription, counted from 0; crop is the path you "
                        "gave read_image")
    return {"checked": len(entries), "problems": problems}


def _manifest_files(workspace: Path) -> set[str]:
    """Names of the crops listed in any ``manifest.json`` of the workspace."""
    files: set[str] = set()
    for manifest in workspace.rglob("manifest.json"):
        if manifest.is_symlink() or not manifest.is_file():
            continue
        try:
            entries = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(entries, list):
            files |= {str(e["file"]) for e in entries if isinstance(e, dict) and e.get("file")}
    return files


def _entry_problems(entry: object, data: Any, workspace: Path, made: Collection[str],
                    opened: Collection[str]) -> list[str]:
    if not isinstance(entry, dict):
        return [f"not an object: {entry!r}"]
    missing = [key for key in PROMOTION_KEYS[:4] if key not in entry]
    if missing:
        return [f"missing {', '.join(missing)}"]
    r, s, n, w = (entry[key] for key in PROMOTION_KEYS[:4])
    try:
        word = data["recipes"][r]["sections"][s]["lines"][n]["words"][w]
    except (KeyError, IndexError, TypeError):
        return [f"bad indices {entry!r}"]
    problems = []
    if entry.get("text") and word.get("text") != entry["text"]:
        problems.append(f"text {entry['text']!r} != word at recipes[{r}].sections[{s}]"
                        f".lines[{n}].words[{w}] {word.get('text')!r}")
    crop = entry.get("crop")
    if not crop:
        return [*problems, "no 'crop' cited"]
    try:
        _, name = resolve_guest(workspace, crop)
    except ValueError as e:
        return [*problems, f"cited crop: {e}"]
    if Path(name).name not in made:
        problems.append(f"cited crop {crop!r} is not in any crop manifest")
    elif name not in opened:
        problems.append(f"cited crop {crop!r} was never read with read_image; open it, "
                        "check the word, then validate again")
    return problems


def find_uncertain(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """The uncertain words of a transcription JSON, and how many have each status.

    Text-only stages need them without paging through the whole file.
    """
    target, name = resolve_guest(ctx.workspace, args.get("path"))
    if not target.is_file():
        return {"error": f"no such file: {name}"}
    data = json.loads(target.read_text(encoding="utf-8"))
    counts = {"certain": 0, "uncertain": 0, "gave_up": 0}
    found: dict[str, list[dict[str, Any]]] = {"uncertain": [], "gave_up": []}
    for ri, recipe in enumerate(data.get("recipes", [])):
        for si, section in enumerate(recipe.get("sections", [])):
            for li, line in enumerate(section.get("lines", [])):
                for wi, word in enumerate(line.get("words", [])):
                    status = word.get("status")
                    if status in counts:
                        counts[status] += 1
                    if status in found:
                        entry = {"recipe": ri, "section": si, "line": li, "word_index": wi,
                                 "text": word.get("text")}
                        if status == "uncertain":
                            entry["candidates"] = word.get("candidates")
                        found[status].append(entry)
    result: dict[str, Any] = {"path": name, "counts": counts, "uncertain": found["uncertain"]}
    if args.get("include_gave_up"):
        result["gave_up"] = found["gave_up"]
    return result

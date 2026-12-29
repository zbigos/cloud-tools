#!/usr/bin/env python3
"""Fail when a folder's README is missing or doesn't mention one of its files.

Keeps the "what is in here" tables true: whoever adds a module has to say what it is for.
Covers every folder with tracked .py or .sh files. ``__init__.py`` and ``__main__.py``
need no mention, and neither does a test file whose name says what it tests.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNLISTED = {"__init__.py", "__main__.py"}


def code_files() -> dict[Path, list[str]]:
    """File names by folder, tracked or new, as far as a README has to mention them."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py", "*.sh"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    folders: dict[Path, list[str]] = {}
    for path in map(Path, listed):
        if (ROOT / path).is_file():
            names = folders.setdefault(path.parent, [])
            if path.name not in UNLISTED and not path.name.startswith("test_"):
                names.append(path.name)
    return folders


def problems() -> list[str]:
    """One line per missing README and per file a README leaves out."""
    found = []
    for folder, names in sorted(code_files().items()):
        readme = ROOT / folder / "README.md"
        if not readme.is_file():
            found.append(f"{folder}/README.md is missing")
            continue
        text = readme.read_text(encoding="utf-8")
        found += [f"{folder}/README.md doesn't mention {name}" for name in sorted(names) if name not in text]
    return found


def main() -> int:
    """Print the problems. The exit code is 1 if there are any."""
    found = problems()
    for line in found:
        print(line, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

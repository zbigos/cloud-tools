#!/usr/bin/env python3
"""Fail when a source file grows past the size limit.

Target: 250 lines. Hard limit: 350, without exceptions.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

TARGET = 250
LIMIT = 350
SUFFIXES = {".py", ".sh", ".html", ".md"}
ROOT = Path(__file__).resolve().parents[1]


def sizes() -> dict[str, int]:
    """Line counts of tracked and new files (new ones count before they are committed)."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    out = {}
    for name in listed:
        path = ROOT / name
        if path.suffix in SUFFIXES and path.is_file():
            out[name] = len(path.read_text(encoding="utf-8").splitlines())
    return out


def main() -> int:
    """Report files over the target and fail on files over the limit."""
    found = sorted(sizes().items())
    if over_target := [f"{name}: {size} lines" for name, size in found if TARGET < size <= LIMIT]:
        print(f"over the {TARGET}-line target:\n  " + "\n  ".join(over_target))
    if too_long := [f"{name}: {size} lines (limit {LIMIT})" for name, size in found if size > LIMIT]:
        print("too long, split these:\n  " + "\n  ".join(too_long), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Fail when a source file grows past the size limit.

Target: 250 lines. Hard limit: 350. Files that were already over the limit
are listed in ``scripts/file_size_baseline.json`` with the size they had;
they may shrink but never grow. When one drops under the limit, delete its
entry (``--update`` does it for you).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TARGET = 250
LIMIT = 350
SUFFIXES = {".py", ".sh", ".html", ".md"}
ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("file_size_baseline.json")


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="shrink the baseline to today's sizes")
    args = parser.parse_args()

    found = sizes()
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    if args.update:
        kept = {n: min(limit, found[n]) for n, limit in baseline.items() if found.get(n, 0) > LIMIT}
        BASELINE.write_text(json.dumps(kept, indent=2, sort_keys=True) + "\n")
        print(f"baseline: {len(baseline)} -> {len(kept)} file(s)")
        return 0

    errors = [f"{n}: {size} lines (limit {baseline.get(n, LIMIT)})"
              for n, size in sorted(found.items()) if size > baseline.get(n, LIMIT)]
    warnings = [f"{n}: {size} lines" for n, size in sorted(found.items())
                if TARGET < size <= LIMIT]
    if warnings:
        print(f"over the {TARGET}-line target:\n  " + "\n  ".join(warnings))
    if errors:
        print("too long, split these:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""``cloudctl archive`` and ``unarchive``: hide jobs from the dashboard and bring them back.

Without ``--yes`` both only list what they would change. Nothing is ever deleted.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
from datetime import datetime, timedelta, timezone

from ..schema import Job
from ..store import JobStore
from .common import Commands, open_store


_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)([smhd])?$")
_DURATION_MULT = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def _parse_duration(text: str) -> float:
    """'4m' -> 240s, '1h' -> 3600s, '2d', bare number = seconds."""
    match = _DURATION_RE.match(text.strip())
    if not match:
        raise ValueError(f"duration must be like 4m, 1h, 2d (got {text!r})")
    return float(match.group(1)) * _DURATION_MULT[match.group(2) or "s"]


def _select_jobs(store: JobStore, args: argparse.Namespace) -> list[Job]:
    """Jobs matching --name glob and/or --older-than; terminal only by default."""
    jobs = store.list_jobs()
    if args.name:
        jobs = [j for j in jobs if fnmatch.fnmatchcase(j.name or "", args.name)]
    if args.older_than:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=_parse_duration(args.older_than))
        jobs = [j for j in jobs if j.updated_at < cutoff]
    if not args.force:
        jobs = [j for j in jobs if j.is_terminal]
    return jobs


def cmd_archive(args: argparse.Namespace) -> int:
    """Hide finished jobs that match. ``--force`` takes unfinished ones too."""
    if not args.name and not args.older_than:
        raise SystemExit("archive needs --name <glob> and/or --older-than <duration>")
    store = open_store(args)
    jobs = [j for j in _select_jobs(store, args) if not j.archived]
    if not jobs:
        print("no jobs match")
        return 0
    print(f"{len(jobs)} job(s) to archive:")
    for j in reversed(jobs):
        print(f"  {j.id[:8]} {j.name:28s} {j.status.value} updated={j.updated_at.isoformat()}")
    if not args.yes:
        print("dry run: pass --yes to archive (nothing is deleted)")
        return 0
    changed = store.set_archived([j.id for j in jobs], archived=True,
                                 include_non_terminal=args.force)
    print(f"archived {len(changed)} job(s)")
    return 0


def cmd_unarchive(args: argparse.Namespace) -> int:
    """Undo ``archive``. Jobs that were archived for their age stay archived."""
    if not args.all and not args.name:
        raise SystemExit("unarchive needs --name <glob> or --all")
    store = open_store(args)
    jobs = store.list_jobs()
    if not args.all:
        jobs = [j for j in jobs if fnmatch.fnmatchcase(j.name or "", args.name)]
    jobs = [j for j in jobs if j.archived]
    if not jobs:
        print("no archived jobs match")
        return 0
    print(f"{len(jobs)} archived job(s) to unarchive:")
    for j in reversed(jobs):
        print(f"  {j.id[:8]} {j.name:28s} {j.status.value}")
    if not args.yes:
        print("dry run: pass --yes to unarchive")
        return 0
    changed = store.set_archived([j.id for j in jobs], archived=False)
    print(f"unarchived {len(changed)} job(s)")
    return 0


def add_archive(sub: Commands) -> None:
    """Register ``cloudctl archive``."""
    archive = sub.add_parser(
        "archive", help="flag jobs as archived (hidden from dashboard, kept in /archive)")
    archive.add_argument("--name", default=None,
                         help="glob on job name, e.g. '*trace-review*'")
    archive.add_argument("--older-than", default=None,
                         help="only jobs last updated longer ago than this (4m, 1h, 2d)")
    archive.add_argument("--force", action="store_true",
                         help="also archive non-terminal jobs (hidden from Pending/Active)")
    archive.add_argument("--yes", action="store_true",
                         help="actually archive; without it, only list matches")
    archive.set_defaults(func=cmd_archive)


def add_unarchive(sub: Commands) -> None:
    """Register ``cloudctl unarchive``."""
    unarchive = sub.add_parser("unarchive", help="bring archived jobs back to the dashboard")
    unarchive.add_argument("--name", default=None, help="glob on job name")
    unarchive.add_argument("--all", action="store_true", help="unarchive everything")
    unarchive.add_argument("--yes", action="store_true",
                           help="actually unarchive; without it, only list matches")
    unarchive.set_defaults(func=cmd_unarchive)

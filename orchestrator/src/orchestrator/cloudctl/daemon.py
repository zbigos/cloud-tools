"""Commands about the daemon: ``state``, ``settings``, ``scheduler`` and ``restart``.

They go through the database, so all but ``restart`` also work while no daemon is running.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone

from .. import settings
from ..daemon import InstanceLock
from ..heartbeat import TICK_KEY, current_daemon
from ..server import SCHEDULER_KEY
from .common import Commands, open_store


def cmd_state(args: argparse.Namespace) -> int:
    """Print job counts, pods and settings as JSON."""
    # state() needs a running app (external-pod discovery etc.); the
    # JSON the daemon serves on /api/state is the same data. Locally we
    # can only show the store-backed parts, so print job counts.
    store = open_store(args)
    jobs = store.list_jobs()
    counts: dict[str, int] = {}
    for j in jobs:
        counts[j.status.value] = counts.get(j.status.value, 0) + 1
    print(json.dumps({
        "db": str(store.path),
        "jobs": len(jobs), "by_status": counts,
        "pods": len(store.list_pods()),
        "settings": store.list_settings(),
    }, indent=2))
    return 0


def cmd_settings(args: argparse.Namespace) -> int:
    """Show the settings, or change one (checked the same way as in the UI)."""
    store = open_store(args)
    if not args.key:
        stored = store.list_settings()
        print(json.dumps({key: stored.get(key, f"{s.default:g}") for key, s in settings.SETTINGS.items()}, indent=2))
        return 0
    if args.value is None:
        print(f"usage: cloudctl settings <key> <value> (key={args.key!r})", file=sys.stderr)
        return 2
    try:
        settings.put(store, args.key, args.value)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print(f"{args.key} = {args.value}")
    return 0


def cmd_scheduler(args: argparse.Namespace) -> int:
    """Start/stop/report the scheduler flag, like the buttons in the UI. Applies from the next tick."""
    store = open_store(args)
    if args.action == "status":
        running = store.get_setting(SCHEDULER_KEY, "0") == "1"
        print("scheduler running" if running else "scheduler stopped")
        return 0
    store.set_setting(SCHEDULER_KEY, "1" if args.action == "start" else "0")
    print(f"scheduler {'running' if args.action == 'start' else 'stopped'}")
    return 0


def cmd_restart(args: argparse.Namespace) -> int:
    """Make the daemon load the code now on disk. Running jobs are not disturbed."""
    store = open_store(args)
    before, pid = current_daemon(store), InstanceLock(store.path).holder()
    if before is None or pid is None:
        print(f"no daemon is running on {store.path}", file=sys.stderr)
        return 1
    asked_at = datetime.now(timezone.utc).isoformat()
    os.kill(pid, signal.SIGHUP)
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        now, last_tick = current_daemon(store), store.get_setting(TICK_KEY) or ""
        if now and now["started_at"] > asked_at and last_tick > now["started_at"]:
            print(f"restarted: pid {now['pid']}, {now['url']}, {now['reattached']} running CPU job(s) reattached")
            return 0
        time.sleep(0.1)
    still = InstanceLock(store.path).holder()
    print("the daemon did not come back within "
          f"{args.timeout:g}s; " + (f"pid {still} is still running, see its log" if still else
                                    "it is not running, start it by hand. CPU jobs go on without it"), file=sys.stderr)
    return 1


def add_state(sub: Commands) -> None:
    """Register ``cloudctl state``."""
    state = sub.add_parser("state", help="store summary (db, job counts, pods)")
    state.set_defaults(func=cmd_state)


def add_settings(sub: Commands) -> None:
    """Register ``cloudctl settings``. Its help lists every setting."""
    known = "\n".join(f"  {key:26s}{s.help} (default {s.default:g})" for key, s in settings.SETTINGS.items())
    change = sub.add_parser("settings", help="show or change the daemon's settings",
                            formatter_class=argparse.RawDescriptionHelpFormatter, epilog=f"settings:\n{known}")
    change.add_argument("key", nargs="?")
    change.add_argument("value", nargs="?")
    change.set_defaults(func=cmd_settings)


def add_scheduler(sub: Commands) -> None:
    """Register ``cloudctl scheduler``."""
    scheduler = sub.add_parser("scheduler", help="start, stop or report the scheduler")
    scheduler.add_argument("action", choices=["start", "stop", "status"])
    scheduler.set_defaults(func=cmd_scheduler)


def add_restart(sub: Commands) -> None:
    """Register ``cloudctl restart``."""
    restart = sub.add_parser("restart", help="restart the daemon with the code now on disk, without disturbing jobs")
    restart.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for it to come back")
    restart.set_defaults(func=cmd_restart)

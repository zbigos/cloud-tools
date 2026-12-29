"""``cloudctl``: inspect and drive the orchestrator from the terminal.

Works on the database, and signals the daemon for ``restart``. This module builds the parser;
each group of commands has its own module:

    cloudctl jobs [--status running] [--kind ml] [--limit 20]
    cloudctl show <job_id>
    cloudctl trace <job_id> [--format text|json] [--turn N | --from A --to B]
                            [--messages] [--dump [PATH]]
    cloudctl state
    cloudctl wait <job_id> [--poll 5]
    cloudctl resume <job_id>
    cloudctl budget <job_id> [<dollars>]
    cloudctl settings [<key> <value>]
    cloudctl restart
    cloudctl scheduler start|stop|status
    cloudctl archive --name '*trace-review*' | --older-than 4m [--yes]
    cloudctl unarchive --name '*trace-review*' | --all [--yes]
"""

from __future__ import annotations

import argparse

from . import archive, daemon, jobs, trace

# In the order of ``cloudctl --help``.
COMMANDS = (jobs.add_jobs, trace.add_trace, daemon.add_state, jobs.add_wait, archive.add_archive,
            archive.add_unarchive, jobs.add_show, jobs.add_budget, daemon.add_settings,
            daemon.add_scheduler, jobs.add_resume, daemon.add_restart)


def build_parser() -> argparse.ArgumentParser:
    """All commands. ``--db`` is accepted before and after the command."""
    parser = argparse.ArgumentParser(prog="cloudctl")
    parser.add_argument("--db", default=None,
                        help="SQLite path (default: $ORCHESTRATOR_DB or the XDG default)")
    sub = parser.add_subparsers(dest="command", required=True)
    for add in COMMANDS:
        add(sub)
    for cmd in sub.choices.values():
        # SUPPRESS so a --db given before the subcommand is not clobbered
        # by a subparser default; accepted in either position.
        cmd.add_argument("--db", default=argparse.SUPPRESS,
                         help="SQLite path (default: $ORCHESTRATOR_DB or the XDG default)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command and return its exit code."""
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared by the command modules: opening the database that ``--db`` names."""

from __future__ import annotations

import argparse
from typing import TypeAlias

from ..store import JobStore

# What ``parser.add_subparsers()`` returns. Quoted, because the class can't be subscripted at run time.
Commands: TypeAlias = "argparse._SubParsersAction[argparse.ArgumentParser]"


def open_store(args: argparse.Namespace) -> JobStore:
    """The database named by ``--db``, else the default one. Creates it if there is none."""
    return JobStore(args.db) if args.db else JobStore()

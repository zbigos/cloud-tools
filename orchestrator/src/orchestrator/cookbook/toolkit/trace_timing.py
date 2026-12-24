#!/usr/bin/env python3
"""Compute per-command durations from a subagent's JSONL transcript.

Usage: python3 -I trace_timing.py <agent-output.jsonl>

Pairs each assistant tool_use with the following user tool_result using
the transcript's ISO timestamps and prints: a per-tool table (count,
total, mean, max) and the 15 longest calls with a snippet of their
input. Timestamps are required; entries without them are counted but
not timed. This is for trace-summary subagents: run it, don't dump
the transcript into context.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from typing import NamedTuple


class PendingCall(NamedTuple):
    """A tool call without its result yet."""

    tool: str
    input: object
    started: datetime


class TimedCall(NamedTuple):
    """A finished tool call. Sorts by duration."""

    seconds: float
    tool: str
    snippet: str


def parse_ts(s: str) -> datetime | None:
    """None if it isn't an ISO time."""
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def main() -> None:
    """Print the timing tables for one transcript."""
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    pending: dict[str, PendingCall] = {}  # by tool_use id
    timed: list[TimedCall] = []
    untimed = 0
    with open(args.transcript, encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = parse_ts(entry.get("timestamp", ""))
            msg = entry.get("message", {})
            blocks = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(blocks, list):
                continue
            for b in blocks:
                if b.get("type") == "tool_use" and ts:
                    pending[b["id"]] = PendingCall(b.get("name", "?"), b.get("input", {}), ts)
                elif b.get("type") == "tool_result":
                    rec = pending.pop(b.get("tool_use_id"), None)
                    if rec and ts:
                        tool, inp, start = rec
                        timed.append(TimedCall(max(0.0, (ts - start).total_seconds()),
                                               tool, snippet(inp)))
                    elif rec:
                        untimed += 1

    print(f"timed tool calls: {len(timed)} (untimed: {untimed})")
    by_tool: defaultdict[str, list[float]] = defaultdict(list)
    for d, tool, _ in timed:
        by_tool[tool].append(d)
    print(f"{'tool':<14} {'count':>5} {'total s':>9} {'mean s':>8} {'max s':>8}")
    for tool, ds in sorted(by_tool.items(), key=lambda kv: -sum(kv[1])):
        print(f"{tool:<14} {len(ds):>5} {sum(ds):>9.1f} {sum(ds)/len(ds):>8.1f} "
              f"{max(ds):>8.1f}")
    print(f"total tool time: {sum(d for d, _, _ in timed):.1f} s")
    print(f"\nlongest {args.top} calls:")
    for d, tool, snip in sorted(timed, reverse=True)[:args.top]:
        print(f"  {d:7.1f}s  {tool:<12} {snip}")


def snippet(inp: object, limit: int = 110) -> str:
    """What a call was about, on one line."""
    if isinstance(inp, dict):
        for key in ("command", "file_path", "skill", "description", "prompt"):
            if key in inp:
                return str(inp[key])[:limit].replace("\n", " ⏎ ")
        return json.dumps(inp)[:limit]
    return str(inp)[:limit]


if __name__ == "__main__":
    main()

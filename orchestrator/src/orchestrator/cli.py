"""``orchestrator`` command: run the daemon (scheduler + web UI).

Usage::

    orchestrator [--db PATH] [--host 127.0.0.1] [--port 8080] [--tick 5]
"""

from __future__ import annotations

import argparse
import logging
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

from .daemon import AlreadyRunning, InstanceLock, serve
from .db_schema import DatabaseTooNewError
from .podctl_client import PodctlClient
from .server import OrchestratorApp, make_server
from .store import JobStore, default_db_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="orchestrator", description=__doc__)
    parser.add_argument("--db", default=None, help="SQLite path (default: $ORCHESTRATOR_DB or "
                        "$XDG_DATA_HOME/orchestrator/jobs.db)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tick", type=float, default=5.0, help="scheduler tick, seconds")
    parser.add_argument("--owner", default="operator", help="owner_id for jobs/pods created via the UI")
    parser.add_argument("--podctl", default="podctl", help="podctl binary to run")
    parser.add_argument("--no-discovery", action="store_true", help="Do not shell out to podctl for discovery")
    parser.add_argument("--cpu-executor", action="store_true",
                        help="Run CPU jobs via `podctl run` (off by default; ML pods stay dry-run)")
    parser.add_argument("--base-dir", default=None,
                        help="Directory that relative upload/download paths in CPU specs resolve against")
    parser.add_argument("--agent-http", default=None, metavar="BASE_URL",
                        help="Enable the ML-agent runtime against an OpenAI-compatible chat "
                             "endpoint, e.g. http://127.0.0.1:8088 from `podctl model tunnel`")
    parser.add_argument("--agents-dir", default=None,
                        help="Root for per-job agent workspaces (default: $XDG_DATA_HOME/orchestrator/agents)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        with InstanceLock(Path(args.db).expanduser() if args.db else default_db_path()):
            serve(*build(args))
    except (AlreadyRunning, DatabaseTooNewError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def build(args: argparse.Namespace) -> tuple[OrchestratorApp, ThreadingHTTPServer]:
    store = JobStore(args.db) if args.db else JobStore()
    client = PodctlClient(args.podctl)
    executor = None
    if args.cpu_executor:
        from .executor import PodctlExecutor
        executor = PodctlExecutor(podctl_bin=args.podctl, client=client,
                                  base_dir=Path(args.base_dir) if args.base_dir else None)
    app = OrchestratorApp(store, owner_id=args.owner, tick_seconds=args.tick,
                          discover=(lambda: []) if args.no_discovery else None,
                          cpu_executor=executor, podctl=client)
    if args.agent_http:
        from .agent import AgentRuntime, HttpChatBackend
        from .cookbook import prepare_hook
        app.agent_runtime = AgentRuntime(
            store, app.router, backend=HttpChatBackend(args.agent_http),
            transition=app._transition, notify_progress=app.notify_progress,
            agents_root=args.agents_dir, prepare=prepare_hook)
        print(f"agent runtime: HTTP chat backend at {args.agent_http}", flush=True)
    server = make_server(app, args.host, args.port)
    print(f"orchestrator on http://{args.host}:{server.server_address[1]} "
          f"(db: {store.path}, scheduler {'running' if app.scheduler_running() else 'stopped'})",
          flush=True)
    return app, server


if __name__ == "__main__":
    sys.exit(main())

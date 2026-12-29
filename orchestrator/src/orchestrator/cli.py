"""``orchestrator`` command: run the daemon (scheduler + web UI).

Usage::

    orchestrator [--db PATH] [--host 127.0.0.1] [--port 8080] [--tick 5]
"""

from __future__ import annotations

import argparse
import logging
import sys
from functools import partial
from pathlib import Path

from .daemon import AlreadyRunning, InstanceLock, serve
from .cpu_jobs.podctl_client import PodctlClient
from .agent import BwrapSandbox
from .agent.sandbox import GIB, SandboxLimits
from .server import OrchestratorApp, make_server
from .store import DatabaseTooNewError, JobStore, default_db_path
from .web.handler import WebServer


def build_parser() -> argparse.ArgumentParser:
    """The options of ``orchestrator``."""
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
    parser.add_argument("--agent-temperature", type=float, default=None, metavar="T",
                        help="Sampling temperature for agents (default: not sent, so the server's "
                             "own setting for the model applies)")
    parser.add_argument("--sandbox-memory-gb", type=float, default=4, metavar="GB",
                        help="Address space per process in an agent's sandbox; 0 for no limit (default: 4)")
    parser.add_argument("--sandbox-processes", type=int, default=512, metavar="N",
                        help="Processes and threads per agent command; 0 for no limit (default: 512)")
    parser.add_argument("--sandbox-file-gb", type=float, default=2, metavar="GB",
                        help="Largest file an agent command may write; 0 for no limit (default: 2)")
    return parser


def sandbox_limits(args: argparse.Namespace) -> SandboxLimits:
    """The ``--sandbox-*`` options as limits, where 0 means none."""
    return SandboxLimits(memory_bytes=int(args.sandbox_memory_gb * GIB) or None,
                         processes=args.sandbox_processes or None,
                         file_bytes=int(args.sandbox_file_gb * GIB) or None)


def main(argv: list[str] | None = None) -> int:
    """Run the daemon until it is told to stop. Returns 1 if another one already uses the database."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        with InstanceLock(Path(args.db).expanduser() if args.db else default_db_path()):
            serve(*build(args))
    except (AlreadyRunning, DatabaseTooNewError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def build(args: argparse.Namespace) -> tuple[OrchestratorApp, WebServer]:
    """The app and its web server. The server's scheduler thread is already ticking when this returns."""
    store = JobStore(args.db) if args.db else JobStore()
    client = PodctlClient(args.podctl)
    executor = None
    if args.cpu_executor:
        from .cpu_jobs.executor import PodctlExecutor
        executor = PodctlExecutor(podctl_bin=args.podctl, client=client,
                                  base_dir=Path(args.base_dir) if args.base_dir else None)
    app = OrchestratorApp(store, owner_id=args.owner, tick_seconds=args.tick,
                          discover=(lambda: []) if args.no_discovery else None,
                          cpu_executor=executor, podctl=client)
    if args.agent_http:
        from .agent import AgentRuntime, HttpChatBackend
        from .cookbook import prepare_hook
        app.agent_runtime = AgentRuntime(
            store, app.router,
            backend=HttpChatBackend(args.agent_http, temperature=args.agent_temperature),
            sandbox_factory=partial(BwrapSandbox, limits=sandbox_limits(args)),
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

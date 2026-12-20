"""``python -m orchestrator`` — same as the ``orchestrator`` command."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

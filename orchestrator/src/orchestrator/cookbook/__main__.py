"""``python -m orchestrator.cookbook`` — same as the cookbook CLI."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

"""The CLI on the offline ``fake`` provider."""

import json
from pathlib import Path
from typing import Any

from click.testing import CliRunner, Result

from podctl.cli import main


class FakeCloud:
    """The ``fake`` provider behind the CLI, plus a look at its state file."""

    def __init__(self, tmp_path: Path) -> None:
        self.dir = tmp_path
        self.config = tmp_path / "config.toml"
        self.state = tmp_path / "state.json"
        self.events_path = tmp_path / "events.jsonl"

    def cli(self, *args: str) -> Result:
        return CliRunner().invoke(main, list(args))

    def configure(self, **settings: object) -> None:
        lines = ['default_provider = "fake"', "[providers.fake]", f'state_file = "{self.state}"',
                 f'ssh_private_key = "{self.dir}/id"', 'ssh_host = "127.0.0.1"']
        lines += [f"{key} = {json.dumps(value)}" for key, value in settings.items()]
        self.config.write_text("\n".join(lines) + "\n")

    def pods(self) -> list[dict[str, Any]]:
        return json.loads(self.state.read_text()) if self.state.exists() else []

    def events(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.events_path.read_text().splitlines()]

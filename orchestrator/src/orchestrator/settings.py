"""Settings an operator can change while the daemon runs, kept in the ``meta`` table.

``cloudctl settings`` and the daemon both go through here, so they agree on limits.
Values are read when they are used: a change applies from the next tick.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


class SettingsStore(Protocol):
    """The part of ``JobStore`` that settings need."""

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        """The stored text, or ``default``."""

    def set_setting(self, key: str, value: str) -> None:
        """Store the text, replacing what was there."""


@dataclass(frozen=True)
class Setting:
    """A number with a default and limits. ``whole`` means integers only."""

    default: float
    low: float
    high: float
    help: str
    whole: bool = True

    def parse(self, key: str, text: str) -> float:
        """The value of ``text``. Raises ``ValueError``, naming ``key``, if it isn't allowed."""
        try:
            value = int(text) if self.whole else float(text)
        except ValueError:
            raise ValueError(f"{key} must be {'an integer' if self.whole else 'a number'}, got {text!r}") from None
        if not self.low <= value <= self.high:  # also false for nan
            raise ValueError(f"{key} must be {self.low:g}..{self.high:g}, got {text}")
        return value


SETTINGS: Mapping[str, Setting] = {
    "archive_threshold_h": Setting(24.0, 0.01, 24 * 365, "hours before a finished job moves to the archive", False),
    "max_in_flight_ml": Setting(1, 1, 16, "agents running at once"),
    "launch_batch": Setting(2, 1, 16, "CPU pods started per tick"),
    "max_cpu_pods": Setting(16, 1, 64, "CPU pods alive at once"),
    "max_vcpus": Setting(64, 2, 100_000, "vCPUs of all CPU pods of the account together"),
    "max_gpus": Setting(8, 1, 10_000, "GPUs of all pods of the account together"),
    "default_agent_budget_usd": Setting(5.0, 0.01, 10_000, "CPU pod budget of an agent that has none set", False),
    "min_pod_minutes": Setting(10.0, 1, 24 * 60, "don't start a pod that would leave one with less time", False),
}


def get(store: SettingsStore, key: str) -> float:
    """The current value; the default if it isn't set or a hand edit made it invalid."""
    setting = SETTINGS[key]
    text = store.get_setting(key)
    if text is None:
        return setting.default
    try:
        return setting.parse(key, text)
    except ValueError:
        return setting.default


def put(store: SettingsStore, key: str, text: str) -> None:
    """Check and store a value. Raises ``ValueError`` for an unknown key or a value out of range."""
    if key not in SETTINGS:
        raise ValueError(f"unknown setting {key!r} (known: {', '.join(SETTINGS)})")
    store.set_setting(key, str(SETTINGS[key].parse(key, text)))

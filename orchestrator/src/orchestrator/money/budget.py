"""How long an agent's CPU pods may run on its budget. Arithmetic only: no I/O, no clock.

An agent gets a sum of money for the pods it starts. Every pod is entitled to the same
time: with $10 and two $1/hr pods, 5 hours each. Time a pod can't use, because it has a
limit of its own, goes to the others.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

HORIZON = timedelta(days=30)  # as far as a deadline goes when money isn't the limit


@dataclass(frozen=True)
class Slot:
    """One pod's claim: what it costs per hour and when it must stop anyway."""

    key: str
    rate: float
    cap_at: datetime | None = None


def cost(rate_per_hr: float, seconds: float) -> float:
    """In dollars. A negative time costs nothing."""
    return rate_per_hr * max(0.0, seconds) / 3600


def allocate(remaining_usd: float, slots: Sequence[Slot], now: datetime) -> dict[str, datetime]:
    """The time each pod is entitled to stop at, spending at most ``remaining_usd`` together."""
    horizon = HORIZON.total_seconds()
    limit = {s.key: horizon if s.cap_at is None else min(horizon, max(0.0, (s.cap_at - now).total_seconds()))
             for s in slots}
    money = max(0.0, remaining_usd)
    seconds = {s.key: limit[s.key] for s in slots if s.rate <= 0}  # costs nothing, takes nothing
    open_slots = [s for s in slots if s.rate > 0]
    while open_slots:
        burn = sum(s.rate for s in open_slots) / 3600
        share = money / burn
        capped = [s for s in open_slots if limit[s.key] <= share]
        if not capped:
            seconds.update({s.key: share for s in open_slots})
            break
        for s in capped:  # these can't use their share: the rest of it goes to the others
            seconds[s.key] = limit[s.key]
            money = max(0.0, money - cost(s.rate, limit[s.key]))
        open_slots = [s for s in open_slots if s.key not in seconds]
    return {key: now + timedelta(seconds=value) for key, value in seconds.items()}

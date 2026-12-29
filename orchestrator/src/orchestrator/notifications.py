"""Notification routing: job/pod events -> subscribers.

This is the whole notification layer: an :class:`Event` describes *what happened*
(a job was queued, changed status, made progress, a pod was provisioned
or terminated), a :class:`Subscriber` describes *who gets told* (a webhook
URL, a chat JSONL file a chat session polls, or stdout), and the
:class:`Router` records every event in the store and fans it out to the
matching subscribers. Delivery is best-effort: a dead webhook never
breaks the scheduler.

Subscribers are settings, persisted as JSON in the store's ``meta``
table (see :meth:`Router.subscribers`). Progress
events are throttled per subscriber by ``min_progress_pct``: only
crossings of a multiple of that step are delivered (10% by default).
"""

from __future__ import annotations

import enum
import json
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

from .schema import JobKind, _check_keys, _require_nonempty

if TYPE_CHECKING:
    from .store import JobStore

SUBSCRIBERS_KEY = "notification_subscribers"


class Event(str, enum.Enum):
    """What can happen. Subscribers filter by these values."""

    JOB_QUEUED = "job_queued"
    JOB_STATUS = "job_status"
    JOB_PROGRESS = "job_progress"
    POD_CREATED = "pod_created"
    POD_PROVISIONED = "pod_provisioned"
    POD_TERMINATED = "pod_terminated"
    AGENT_STATUS = "agent_status"    # an ML agent reported progress
    AGENT_MESSAGE = "agent_message"  # an ML agent sent a message to the operator


class Channel(str, enum.Enum):
    """How a subscriber is reached."""

    WEBHOOK = "webhook"  # HTTP POST JSON to target (a URL)
    CHAT = "chat"        # append one JSON line to target (a file a chat polls)
    LOG = "log"          # print to stdout; target ignored


@dataclass(frozen=True)
class Subscriber:
    """Who receives notifications, and which ones."""
    id: str
    name: str
    channel: Channel
    target: str | None = None            # URL (webhook) or file path (chat)
    enabled: bool = True
    events: tuple[str, ...] = ()         # Event values; empty = all events
    kinds: tuple[str, ...] = ()          # JobKind values; empty = cpu + ml
    min_progress_pct: int = 10           # progress step that triggers delivery

    def __post_init__(self) -> None:
        _require_nonempty(self.id, "id")
        _require_nonempty(self.name, "name")
        if not isinstance(self.channel, Channel):
            raise ValueError(f"channel must be a Channel, got {self.channel!r}")
        if self.channel in (Channel.WEBHOOK, Channel.CHAT):
            _require_nonempty(self.target, "target")
        for e in self.events:
            if e not in {ev.value for ev in Event}:
                raise ValueError(f"unknown event {e!r}")
        for k in self.kinds:
            if k not in {kk.value for kk in JobKind}:
                raise ValueError(f"unknown kind {k!r}")
        if not isinstance(self.min_progress_pct, int) or self.min_progress_pct <= 0:
            raise ValueError("min_progress_pct must be a positive int")

    @property
    def wants_all_events(self) -> bool:
        """No filter means every event."""
        return not self.events

    def to_dict(self) -> dict[str, Any]:
        """What is kept in the settings."""
        return {"id": self.id, "name": self.name, "channel": self.channel.value,
                "target": self.target, "enabled": self.enabled,
                "events": list(self.events), "kinds": list(self.kinds),
                "min_progress_pct": self.min_progress_pct}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Subscriber":
        """Raises ``ValueError`` for unknown fields, channels, events and kinds."""
        _check_keys(data, {"id", "name", "channel", "target", "enabled", "events",
                           "kinds", "min_progress_pct"}, {"id", "name", "channel"},
                       "Subscriber")
        try:
            channel = Channel(data["channel"])
        except ValueError:
            raise ValueError(f"channel must be one of {[c.value for c in Channel]}, "
                             f"got {data['channel']!r}") from None
        return cls(id=data["id"], name=data["name"], channel=channel,
                   target=data.get("target"), enabled=bool(data.get("enabled", True)),
                   events=tuple(data.get("events", [])), kinds=tuple(data.get("kinds", [])),
                   min_progress_pct=data.get("min_progress_pct", 10))


class Delivery(TypedDict):
    """Outcome of one delivery attempt."""
    subscriber: str
    ok: bool
    error: NotRequired[str]


@dataclass(frozen=True)
class Notification:
    """One recorded event. ``payload`` carries job/pod details for consumers.

    ``status`` is ``pending`` while deliveries are outstanding, ``sent``
    once every matching subscriber was delivered to, ``partial`` if some
    deliveries failed. ``deliveries`` records one entry per attempt.
    """
    id: str
    event: Event
    message: str
    created_at: datetime
    job_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"
    deliveries: tuple[Delivery, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """What a webhook or chat file receives. The payload's keys are on the top level."""
        return {"id": self.id, "event": self.event.value, "message": self.message,
                "created_at": self.created_at.isoformat(), "job_id": self.job_id,
                "status": self.status, "deliveries": list(self.deliveries),
                **self.payload}


class Router:
    """Records events in the store and delivers them to matching subscribers."""

    def __init__(self, store: JobStore) -> None:
        self.store = store
        self._last_progress: dict[tuple[str, str], int] = {}  # (subscriber, job) -> last pct sent

    # -- settings ------------------------------------------------------------
    def subscribers(self) -> list[Subscriber]:
        """Everyone who is set up, also those switched off. Empty if the stored list can't be read."""
        raw = self.store.get_setting(SUBSCRIBERS_KEY)
        if not raw:
            return []
        try:
            return [Subscriber.from_dict(d) for d in json.loads(raw)]
        except (ValueError, json.JSONDecodeError):
            return []

    def save_subscribers(self, subs: list[Subscriber]) -> None:
        """Replace the whole list."""
        self.store.set_setting(SUBSCRIBERS_KEY, json.dumps([s.to_dict() for s in subs]))

    def add_subscriber(self, *, name: str, channel: Channel, target: str | None = None,
                       events: tuple[str, ...] = (), kinds: tuple[str, ...] = (),
                       min_progress_pct: int = 10) -> Subscriber:
        """Raises ``ValueError`` if the settings make no sense, such as a webhook without a URL."""
        sub = Subscriber(id=uuid.uuid4().hex[:12], name=name, channel=channel, target=target,
                         events=events, kinds=kinds, min_progress_pct=min_progress_pct)
        self.save_subscribers([*self.subscribers(), sub])
        return sub

    def set_enabled(self, sub_id: str, enabled: bool) -> None:
        """Switch a subscriber on or off. An unknown id changes nothing."""
        self.save_subscribers([
            Subscriber.from_dict({**s.to_dict(), "enabled": enabled}) if s.id == sub_id else s
            for s in self.subscribers()])

    def remove(self, sub_id: str) -> None:
        """Forget a subscriber. An unknown id changes nothing."""
        self.save_subscribers([s for s in self.subscribers() if s.id != sub_id])

    # -- dispatch -------------------------------------------------------------
    def emit(self, event: Event, message: str, *, job_id: str | None = None,
             kind: JobKind | None = None, payload: dict[str, Any] | None = None) -> Notification:
        """Record ``event`` and deliver it. Never raises on delivery failure."""
        notification = Notification(
            id=uuid.uuid4().hex, event=event, message=message,
            created_at=datetime.now(timezone.utc), job_id=job_id, payload=dict(payload or {}))
        self.store.record_notification(notification)
        return self._deliver_to_all(notification, kind)

    def _deliver_to_all(self, notification: Notification, kind: JobKind | None) -> Notification:
        """Attempt delivery to every matching subscriber and settle status."""
        deliveries: list[Delivery] = []
        for sub in self.subscribers():
            if sub.enabled and self._matches(sub, notification.event, kind, notification):
                deliveries.append(self._deliver(sub, notification))
        status = "sent" if all(d["ok"] for d in deliveries) else "partial"
        settled = Notification(**{**notification.__dict__, "status": status,
                                  "deliveries": tuple(deliveries)})
        self.store.update_notification(settled)
        return settled

    def retry(self, notification_id: str) -> Notification:
        """Re-deliver a pending/partial notification to matching subscribers."""
        from .schema import JobKind as _Kind
        stored = next((n for n in self.store.list_notifications() if n.id == notification_id), None)
        if stored is None:
            raise KeyError(f"no notification {notification_id!r}")
        kind = _Kind(stored.payload["kind"]) if "kind" in stored.payload else None
        return self._deliver_to_all(stored, kind)

    def _matches(self, sub: Subscriber, event: Event, kind: JobKind | None,
                 notification: Notification) -> bool:
        if not sub.wants_all_events and event.value not in sub.events:
            return False
        if sub.kinds and kind is not None and kind.value not in sub.kinds:
            return False
        if event is Event.JOB_PROGRESS and notification.job_id:
            # Only fire when progress crosses the subscriber's step.
            pct = int(notification.payload.get("progress_pct", 0))
            step = sub.min_progress_pct
            key = (sub.id, notification.job_id)
            if pct // step == self._last_progress.get(key, 0):
                return False
            self._last_progress[key] = pct // step
        return True

    def _deliver(self, sub: Subscriber, notification: Notification) -> Delivery:
        """One delivery attempt. Returns a result entry; never raises."""
        try:
            if sub.channel is Channel.WEBHOOK:
                assert sub.target is not None  # Subscriber.__post_init__ requires it
                req = urllib.request.Request(
                    sub.target, data=json.dumps(notification.to_dict()).encode(),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=5):
                    pass
            elif sub.channel is Channel.CHAT:
                assert sub.target is not None  # as above
                path = Path(sub.target).expanduser()
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(notification.to_dict()) + "\n")
            elif sub.channel is Channel.LOG:
                print(f"[orchestrator:{sub.name}] {notification.event.value}: {notification.message}")
            return {"subscriber": sub.id, "ok": True}
        except Exception as exc:  # best-effort: a dead subscriber must not break the scheduler
            return {"subscriber": sub.id, "ok": False, "error": str(exc)}

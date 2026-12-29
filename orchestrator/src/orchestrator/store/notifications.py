"""The ``notifications`` table: every event, and who has been told about it."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from .database import Database, iso, parse_time

if TYPE_CHECKING:  # notifications.py imports the store
    from ..notifications import Event, Notification


class NotificationTable(Database):
    """Written by :class:`~orchestrator.notifications.Router`."""

    def record_notification(self, notification: Notification) -> None:
        """Persist a notification (see ``orchestrator.notifications``)."""
        from ..notifications import Notification
        if not isinstance(notification, Notification):
            raise TypeError(f"expected Notification, got {type(notification).__name__}")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO notifications(id, job_id, event, message, payload_json, status, "
                "deliveries_json, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                (notification.id, notification.job_id, notification.event.value,
                 notification.message, json.dumps(notification.payload), notification.status,
                 json.dumps(list(notification.deliveries)), iso(notification.created_at)))
            conn.commit()

    def update_notification(self, notification: Notification) -> None:
        """Settle a notification's status/deliveries after delivery attempts."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE notifications SET status=?, deliveries_json=? WHERE id=?",
                (notification.status, json.dumps(list(notification.deliveries)), notification.id))
            conn.commit()

    def list_notifications(self, *, job_id: str | None = None, event: Event | str | None = None,
                           limit: int | None = None) -> list[Notification]:
        """Newest first. ``event`` is an ``Event`` member or its value."""
        from ..notifications import Event, Notification
        where: list[str] = []
        params: list[str] = []
        if job_id is not None:
            where.append("job_id = ?"); params.append(job_id)
        if event is not None:
            where.append("event = ?"); params.append(event.value if isinstance(event, Event) else event)
        sql = "SELECT * FROM notifications" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += " ORDER BY created_at DESC, id" + (f" LIMIT {int(limit)}" if limit else "")
        with self._connect() as conn:
            return [Notification(
                id=row["id"], job_id=row["job_id"], event=Event(row["event"]),
                message=row["message"], created_at=parse_time(row["created_at"]),
                payload=json.loads(row["payload_json"] or "{}"),
                status=row["status"] if "status" in row.keys() else "pending",
                deliveries=tuple(json.loads(row["deliveries_json"] or "[]"))
                if "deliveries_json" in row.keys() else ())
                for row in conn.execute(sql, params)]

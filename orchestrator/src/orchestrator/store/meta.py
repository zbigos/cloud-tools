"""The ``meta`` table: settings and the schema version, as text by key."""

from __future__ import annotations

from .database import Database


class MetaTable(Database):
    """Values are plain text. ``orchestrator/settings.py`` knows types and limits."""

    def schema_version(self) -> str:
        """What the last migration wrote."""
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        return row[0] if row else "0"

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        """The stored text, or ``default`` if the key was never set."""
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        """Store the text, replacing what was there. Checks nothing."""
        with self._connect() as conn:
            conn.execute("INSERT INTO meta(key, value) VALUES(?, ?) "
                         "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
            conn.commit()

    def list_settings(self) -> dict[str, str]:
        """Everything in the table, which includes the daemon's own notes."""
        with self._connect() as conn:
            return {row["key"]: row["value"]
                    for row in conn.execute("SELECT key, value FROM meta ORDER BY key")}

"""The ``meta`` table: settings and the schema version, as text by key."""

from __future__ import annotations

from .database import Database


class MetaTable(Database):
    def schema_version(self) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        return row[0] if row else "0"

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO meta(key, value) VALUES(?, ?) "
                         "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
            conn.commit()

    def list_settings(self) -> dict[str, str]:
        with self._connect() as conn:
            return {row["key"]: row["value"]
                    for row in conn.execute("SELECT key, value FROM meta ORDER BY key")}

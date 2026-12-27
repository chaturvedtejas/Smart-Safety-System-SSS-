"""Saves events in SQLite. All times are local time, in the same text format everywhere."""
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    person TEXT NOT NULL DEFAULT 'Unknown',
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    snapshot BLOB
);
CREATE INDEX IF NOT EXISTS idx_events_time ON events(timestamp);
"""
COUNTS = """COUNT(*) AS total,
    COALESCE(SUM(label = 'Proper Mask'), 0) AS proper,
    COALESCE(SUM(label = 'Improper Mask'), 0) AS improper,
    COALESCE(SUM(label = 'No Mask'), 0) AS no_mask"""


def as_text(moment):
    return moment.isoformat(sep=" ", timespec="seconds")


def with_percent(row):
    row = dict(row)
    row["compliance_pct"] = round(100 * row["proper"] / row["total"], 1) if row["total"] else None
    return row


class EventDB:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()  # the camera thread and web requests share one connection
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def _read(self, sql, values=()):
        with self.lock:
            return self.conn.execute(sql, values).fetchall()

    def log_event(self, label, confidence, person="Unknown", snapshot=None, when=None):
        with self.lock, self.conn:
            return self.conn.execute(
                "INSERT INTO events (timestamp, person, label, confidence, snapshot) VALUES (?, ?, ?, ?, ?)",
                (as_text(when or datetime.now()), person, label, round(confidence, 4), snapshot)).lastrowid

    def recent_events(self, limit=50):
        rows = self._read("SELECT id, timestamp, person, label, confidence, snapshot IS NOT NULL AS has_snapshot "
                          "FROM events ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows]

    def hourly_stats(self):
        """Today, hour by hour."""
        rows = self._read(f"SELECT strftime('%H', timestamp) AS hour, {COUNTS} FROM events "
                          "WHERE timestamp >= ? GROUP BY hour ORDER BY hour", (as_text(datetime.now())[:10],))
        return [with_percent(row) for row in rows]

    def person_stats(self):
        rows = self._read("SELECT person, COUNT(*) AS total, SUM(label != 'Proper Mask') AS violations FROM events "
                          "WHERE person != 'Unknown' GROUP BY person ORDER BY violations DESC, person")
        return [dict(row) for row in rows]

    def summary(self, minutes=5):
        since = as_text(datetime.now() - timedelta(minutes=minutes))
        return with_percent(self._read(f"SELECT {COUNTS} FROM events WHERE timestamp >= ?", (since,))[0])

    def snapshot(self, event_id):
        rows = self._read("SELECT snapshot FROM events WHERE id = ?", (event_id,))
        return rows[0]["snapshot"] if rows else None

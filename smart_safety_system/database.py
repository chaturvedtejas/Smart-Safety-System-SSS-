"""
database.py
────────────────────────────────────────────────────────────────
SQLite event logger for all detection events.

Tables:
  events   — every detection frame result
  snapshots — JPEG blobs for violation frames

Analytics queries exposed:
  • hourly compliance rates
  • per-person violation history
  • top violation times
"""

import os, sqlite3, base64, logging
from datetime import datetime
from config import DB_PATH

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    person      TEXT    DEFAULT 'Unknown',
    label       TEXT    NOT NULL,               -- 'No Mask' | 'Improper Mask' | 'Proper Mask'
    confidence  REAL    NOT NULL,
    face_conf   REAL    DEFAULT 0.0,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER,   -- bounding box
    camera_id   TEXT    DEFAULT 'cam0'
);

CREATE TABLE IF NOT EXISTS snapshots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id    INTEGER REFERENCES events(id),
    image_b64   TEXT,                           -- base64-encoded JPEG
    created_at  TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_events_ts     ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_label  ON events(label);
CREATE INDEX IF NOT EXISTS idx_events_person ON events(person);
"""


class EventDB:
    def __init__(self):
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        logger.info(f"[DB] Connected to {DB_PATH}")

    # ── Write ─────────────────────────────────────────────────

    def log_event(
        self,
        label: str,
        confidence: float,
        person: str = "Unknown",
        face_conf: float = 0.0,
        bbox: tuple = (0, 0, 0, 0),
        camera_id: str = "cam0",
    ) -> int:
        ts = datetime.now().isoformat(sep=" ", timespec="seconds")
        cur = self.conn.execute(
            """
            INSERT INTO events
              (timestamp, person, label, confidence, face_conf, x1, y1, x2, y2, camera_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, person, label, round(confidence, 4), round(face_conf, 4),
             *bbox, camera_id),
        )
        self.conn.commit()
        return cur.lastrowid

    def log_snapshot(self, event_id: int, frame_bgr) -> None:
        """Store a violation frame as base64 JPEG."""
        import cv2
        _, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 70])
        b64    = base64.b64encode(buf.tobytes()).decode()
        self.conn.execute(
            "INSERT INTO snapshots (event_id, image_b64) VALUES (?, ?)",
            (event_id, b64),
        )
        self.conn.commit()

    # ── Read ──────────────────────────────────────────────────

    def recent_events(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def hourly_stats(self) -> list[dict]:
        """Compliance % broken down by hour-of-day."""
        rows = self.conn.execute(
            """
            SELECT
                strftime('%H', timestamp) AS hour,
                COUNT(*) AS total,
                SUM(CASE WHEN label = 'Proper Mask'   THEN 1 ELSE 0 END) AS proper,
                SUM(CASE WHEN label = 'Improper Mask' THEN 1 ELSE 0 END) AS improper,
                SUM(CASE WHEN label = 'No Mask'       THEN 1 ELSE 0 END) AS no_mask
            FROM events
            GROUP BY hour
            ORDER BY hour
            """
        ).fetchall()
        result = []
        for r in rows:
            r = dict(r)
            r["compliance_pct"] = round(r["proper"] / r["total"] * 100, 1) if r["total"] else 0
            result.append(r)
        return result

    def person_stats(self) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT
                person,
                COUNT(*) AS total,
                SUM(CASE WHEN label != 'Proper Mask' THEN 1 ELSE 0 END) AS violations
            FROM events
            WHERE person != 'Unknown'
            GROUP BY person
            ORDER BY violations DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def live_summary(self) -> dict:
        """Last-5-minute window stats for the dashboard."""
        row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN label = 'Proper Mask'   THEN 1 ELSE 0 END) AS proper,
                SUM(CASE WHEN label = 'Improper Mask' THEN 1 ELSE 0 END) AS improper,
                SUM(CASE WHEN label = 'No Mask'       THEN 1 ELSE 0 END) AS no_mask
            FROM events
            WHERE timestamp >= datetime('now', '-5 minutes')
            """
        ).fetchone()
        row = dict(row)
        total = row["total"] or 1
        row["compliance_pct"] = round(row["proper"] / total * 100, 1)
        return row

    def snapshot_for_event(self, event_id: int) -> str | None:
        row = self.conn.execute(
            "SELECT image_b64 FROM snapshots WHERE event_id = ? LIMIT 1",
            (event_id,),
        ).fetchone()
        return row["image_b64"] if row else None

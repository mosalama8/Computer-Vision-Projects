"""Local SQLite persistence for occupancy samples and bay events.

Everything stays on the local machine: no cloud service, no telemetry.  The
database is optional at runtime (logging.enabled can be switched off) and can
be deleted safely; it is recreated on the next start.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock
from typing import Any

UTC = UTC


def _iso(value: datetime | None = None) -> str:
    value = value or datetime.now(UTC)
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat(timespec="seconds")


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


class Storage:
    def __init__(self, path: str | Path, retention_days: int = 30):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    occupied INTEGER NOT NULL,
                    free INTEGER NOT NULL,
                    uncertain INTEGER NOT NULL,
                    total INTEGER NOT NULL,
                    occupancy_pct REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_samples_camera_ts
                    ON samples (camera_id, ts);

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    bay_id TEXT NOT NULL,
                    from_state TEXT NOT NULL,
                    to_state TEXT NOT NULL,
                    score REAL NOT NULL,
                    confidence REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_camera_ts
                    ON events (camera_id, ts);
                """
            )
            cutoff = _iso(datetime.now(UTC) - timedelta(days=max(1, retention_days)))
            self._conn.execute("DELETE FROM samples WHERE ts < ?", (cutoff,))
            self._conn.execute("DELETE FROM events WHERE ts < ?", (cutoff,))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ------------------------------------------------------------- writes
    def record_sample(
        self,
        camera_id: str,
        occupancy: dict[str, Any],
        timestamp: datetime | None = None,
    ) -> None:
        ts = _iso(timestamp)
        with self._lock:
            self._conn.execute(
                "INSERT INTO samples (camera_id, ts, occupied, free, uncertain, total, occupancy_pct) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    camera_id,
                    ts,
                    int(occupancy.get("occupied", 0)),
                    int(occupancy.get("free", 0)),
                    int(occupancy.get("uncertain", 0)),
                    int(occupancy.get("total", 0)),
                    float(occupancy.get("occupancy_pct", 0.0)),
                ),
            )
            self._conn.commit()

    def record_event(
        self,
        camera_id: str,
        bay_id: str,
        from_state: str,
        to_state: str,
        score: float,
        confidence: float,
        timestamp: datetime | None = None,
    ) -> None:
        if from_state == to_state:
            return
        with self._lock:
            self._conn.execute(
                "INSERT INTO events (camera_id, ts, bay_id, from_state, to_state, score, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    camera_id,
                    _iso(timestamp),
                    bay_id,
                    from_state,
                    to_state,
                    float(score),
                    float(confidence),
                ),
            )
            self._conn.commit()

    # -------------------------------------------------------------- reads
    def recent_events(self, camera_id: str, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, camera_id, ts, bay_id, from_state, to_state, score, confidence "
                "FROM events WHERE camera_id = ? ORDER BY id DESC LIMIT ?",
                (camera_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def samples(
        self,
        camera_id: str,
        hours: float = 24.0,
        limit: int = 20000,
    ) -> list[dict[str, Any]]:
        hours = max(0.1, min(float(hours), 24.0 * 30))
        since = _iso(datetime.now(UTC) - timedelta(hours=hours))
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, camera_id, occupied, free, uncertain, total, occupancy_pct "
                "FROM samples WHERE camera_id = ? AND ts >= ? ORDER BY ts ASC LIMIT ?",
                (camera_id, since, int(limit)),
            ).fetchall()
        return [dict(row) for row in rows]

    def trend(
        self,
        camera_id: str,
        hours: float = 24.0,
        bucket_minutes: int | None = None,
    ) -> list[dict[str, Any]]:
        hours = max(0.1, min(float(hours), 24.0 * 30))
        if bucket_minutes is None:
            bucket_minutes = max(1, min(60, int(round(hours * 60.0 / 48.0))))
        bucket_seconds = max(60, int(bucket_minutes) * 60)
        rows = self.samples(camera_id, hours=hours, limit=100000)
        buckets: dict[int, list[float]] = {}
        for row in rows:
            try:
                stamp = _parse(row["ts"])
            except Exception:
                continue
            key = int(stamp.timestamp() // bucket_seconds) * bucket_seconds
            buckets.setdefault(key, []).append(float(row["occupancy_pct"]))
        points: list[dict[str, Any]] = []
        for key in sorted(buckets):
            values = buckets[key]
            points.append(
                {
                    "timestamp": _iso(datetime.fromtimestamp(key, UTC)),
                    "occupancy_pct": round(sum(values) / len(values), 2),
                    "samples": len(values),
                }
            )
        return points

    def event_count(self, camera_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM events WHERE camera_id = ?", (camera_id,)
            ).fetchone()
        return int(row["c"]) if row else 0

    def sample_count(self, camera_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM samples WHERE camera_id = ?", (camera_id,)
            ).fetchone()
        return int(row["c"]) if row else 0

    # -------------------------------------------------------------- export
    def export_samples_csv(self, camera_id: str | None = None) -> str:
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            ["timestamp_utc", "camera_id", "occupied", "free", "uncertain", "total", "occupancy_pct"]
        )
        with self._lock:
            if camera_id:
                rows = self._conn.execute(
                    "SELECT ts, camera_id, occupied, free, uncertain, total, occupancy_pct "
                    "FROM samples WHERE camera_id = ? ORDER BY id ASC",
                    (camera_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT ts, camera_id, occupied, free, uncertain, total, occupancy_pct "
                    "FROM samples ORDER BY id ASC"
                ).fetchall()
        for row in rows:
            writer.writerow(
                [
                    row["ts"],
                    row["camera_id"],
                    row["occupied"],
                    row["free"],
                    row["uncertain"],
                    row["total"],
                    f"{float(row['occupancy_pct']):.1f}",
                ]
            )
        return buffer.getvalue()

    def export_events_csv(self, camera_id: str | None = None) -> str:
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            ["timestamp_utc", "camera_id", "bay_id", "from_state", "to_state", "score", "confidence"]
        )
        with self._lock:
            if camera_id:
                rows = self._conn.execute(
                    "SELECT ts, camera_id, bay_id, from_state, to_state, score, confidence "
                    "FROM events WHERE camera_id = ? ORDER BY id ASC",
                    (camera_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT ts, camera_id, bay_id, from_state, to_state, score, confidence "
                    "FROM events ORDER BY id ASC"
                ).fetchall()
        for row in rows:
            writer.writerow(
                [
                    row["ts"],
                    row["camera_id"],
                    row["bay_id"],
                    row["from_state"],
                    row["to_state"],
                    f"{float(row['score']):.4f}",
                    f"{float(row['confidence']):.4f}",
                ]
            )
        return buffer.getvalue()

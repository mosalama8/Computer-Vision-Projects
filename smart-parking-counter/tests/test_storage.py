"""SQLite logging, trend bucketing, retention and CSV export tests."""

from __future__ import annotations

import csv
import io
from datetime import UTC, datetime, timedelta

import pytest

from parksense.storage import Storage

UTC = UTC


@pytest.fixture
def store(tmp_path) -> Storage:
    storage = Storage(tmp_path / "parksense.db", retention_days=30)
    yield storage
    storage.close()


def occupancy(occupied: int, free: int, uncertain: int = 0) -> dict:
    total = occupied + free + uncertain
    return {
        "occupied": occupied,
        "free": free,
        "uncertain": uncertain,
        "total": total,
        "occupancy_pct": round(100.0 * occupied / total, 1) if total else 0.0,
    }


def test_record_samples_and_counts(store):
    store.record_sample("cam-a", occupancy(3, 5, 2))
    store.record_sample("cam-a", occupancy(4, 6, 0))
    store.record_sample("cam-b", occupancy(1, 1, 0))
    assert store.sample_count("cam-a") == 2
    assert store.sample_count("cam-b") == 1
    assert store.sample_count("missing") == 0
    rows = store.samples("cam-a", hours=24)
    assert [row["occupied"] for row in rows] == [3, 4]
    assert rows[0]["occupancy_pct"] == pytest.approx(30.0)
    assert rows[0]["total"] == 10


def test_trend_buckets_average_samples_and_skip_other_cameras(store):
    base = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=3)
    store.record_sample("cam-a", occupancy(2, 8), timestamp=base + timedelta(minutes=10))
    store.record_sample("cam-a", occupancy(4, 6), timestamp=base + timedelta(minutes=20))
    store.record_sample("cam-a", occupancy(5, 5), timestamp=base + timedelta(minutes=65))
    store.record_sample("cam-b", occupancy(10, 0), timestamp=base + timedelta(minutes=10))
    # A sample outside the requested window is excluded.
    store.record_sample("cam-a", occupancy(0, 10), timestamp=datetime.now(UTC) - timedelta(hours=10))

    points = store.trend("cam-a", hours=6, bucket_minutes=60)
    assert len(points) == 2
    first, second = points
    assert first["timestamp"] == base.isoformat(timespec="seconds")
    assert first["occupancy_pct"] == pytest.approx(30.0)  # mean of 20% and 40%
    assert first["samples"] == 2
    assert second["timestamp"] == (base + timedelta(hours=1)).isoformat(timespec="seconds")
    assert second["occupancy_pct"] == pytest.approx(50.0)
    assert second["samples"] == 1
    # Points are ordered oldest to newest.
    assert [p["timestamp"] for p in points] == sorted(p["timestamp"] for p in points)


def test_trend_uses_sensible_default_buckets(store):
    now = datetime.now(UTC) - timedelta(minutes=5)
    store.record_sample("cam", occupancy(1, 1), timestamp=now)
    day = store.trend("cam", hours=24)
    assert len(day) == 1
    # 24h / 48 target buckets -> 30 minute buckets.
    assert day[0]["occupancy_pct"] == pytest.approx(50.0)
    assert store.trend("cam", hours=24, bucket_minutes=5)[0]["samples"] == 1
    assert store.trend("missing", hours=24) == []


def test_events_are_recorded_only_on_changes_and_ordered_recent_first(store):
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    store.record_event("cam-a", "A1", "uncertain", "occupied", 0.8, 0.75, timestamp=t0)
    store.record_event("cam-a", "A1", "occupied", "occupied", 0.9, 0.9, timestamp=t0)  # ignored
    store.record_event("cam-a", "A1", "occupied", "free", 0.1, 0.9, timestamp=t0 + timedelta(seconds=5))
    store.record_event("cam-b", "B1", "free", "occupied", 0.7, 0.6, timestamp=t0)
    assert store.event_count("cam-a") == 2
    events = store.recent_events("cam-a", limit=10)
    assert [e["to_state"] for e in events] == ["free", "occupied"]
    assert events[0]["from_state"] == "occupied"
    assert events[0]["bay_id"] == "A1"
    assert events[0]["score"] == pytest.approx(0.1)
    assert events[0]["confidence"] == pytest.approx(0.9)
    assert events[0]["ts"] == (t0 + timedelta(seconds=5)).isoformat(timespec="seconds")
    # limit is applied after ordering; values are clamped to 1..500.
    assert len(store.recent_events("cam-a", limit=1)) == 1
    assert len(store.recent_events("cam-a", limit=0)) == 1
    assert store.recent_events("cam-b", limit=10)[0]["bay_id"] == "B1"
    assert store.recent_events("missing", limit=10) == []


def test_exports_include_headers_and_rows(store):
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    store.record_sample("cam-a", occupancy(3, 5, 2), timestamp=t0)
    store.record_sample("cam-b", occupancy(1, 1, 0), timestamp=t0 + timedelta(seconds=10))
    store.record_event("cam-a", "A1", "uncertain", "occupied", 0.81234, 0.74567, timestamp=t0)
    store.record_event("cam-b", "B1", "free", "occupied", 0.7, 0.6, timestamp=t0)

    text = store.export_samples_csv("cam-a")
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == ["timestamp_utc", "camera_id", "occupied", "free", "uncertain", "total", "occupancy_pct"]
    assert len(rows) == 2
    assert rows[1] == [t0.isoformat(timespec="seconds"), "cam-a", "3", "5", "2", "10", "30.0"]
    assert "\r" not in text, "CSV rows use plain \\n line endings"

    all_rows = list(csv.reader(io.StringIO(store.export_samples_csv(None))))
    assert len(all_rows) == 3
    assert {row[1] for row in all_rows[1:]} == {"cam-a", "cam-b"}

    event_rows = list(csv.reader(io.StringIO(store.export_events_csv("cam-a"))))
    assert event_rows[0] == [
        "timestamp_utc",
        "camera_id",
        "bay_id",
        "from_state",
        "to_state",
        "score",
        "confidence",
    ]
    assert event_rows[1] == [
        t0.isoformat(timespec="seconds"),
        "cam-a",
        "A1",
        "uncertain",
        "occupied",
        "0.8123",
        "0.7457",
    ]
    assert len(list(csv.reader(io.StringIO(store.export_events_csv(None))))) == 3


def test_retention_prunes_old_rows_on_open(tmp_path):
    path = tmp_path / "parksense.db"
    storage = Storage(path, retention_days=30)
    old = datetime.now(UTC) - timedelta(days=45)
    fresh = datetime.now(UTC) - timedelta(days=2)
    storage.record_sample("cam", occupancy(1, 1), timestamp=old)
    storage.record_sample("cam", occupancy(2, 0), timestamp=fresh)
    storage.record_event("cam", "A", "free", "occupied", 0.8, 0.7, timestamp=old)
    storage.record_event("cam", "A", "occupied", "free", 0.1, 0.9, timestamp=fresh)
    storage.close()

    reopened = Storage(path, retention_days=30)
    try:
        assert reopened.sample_count("cam") == 1
        assert reopened.event_count("cam") == 1
        remaining = reopened.recent_events("cam", limit=10)
        assert remaining[0]["to_state"] == "free"
    finally:
        reopened.close()


def test_storage_creates_parent_directory_and_persists_across_reopen(tmp_path):
    path = tmp_path / "nested" / "dir" / "history.db"
    first = Storage(path)
    first.record_sample("cam", occupancy(2, 3))
    first.record_event("cam", "A1", "free", "occupied", 0.9, 0.8)
    first.close()
    assert path.exists()
    second = Storage(path)
    try:
        assert second.sample_count("cam") == 1
        assert second.event_count("cam") == 1
    finally:
        second.close()

"""Shared fixtures and helpers for the ParkSense test suite.

Every test builds its own tiny synthetic scene/config inside ``tmp_path`` so the
suite never depends on the shipped demo media or on a pristine
``configs/cameras.yaml``.  The scene is intentionally trivial (a textured car
inside one bay, an empty neighbouring bay, a clean empty-lot reference) so the
tests exercise pipeline mechanics, not real-world accuracy.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow running pytest without installing the package
    sys.path.insert(0, str(ROOT))

from parksense.config import (  # noqa: E402
    AppConfig,
    BayConfig,
    CameraConfig,
    save_config,
)
from parksense.io_utils import write_image  # noqa: E402

WIDTH, HEIGHT = 320, 180
FPS = 12.0

# Two non-overlapping 100x100 bays inside a 320x180 frame.
BAY_A = [[20.0, 40.0], [120.0, 40.0], [120.0, 140.0], [20.0, 140.0]]
BAY_B = [[180.0, 40.0], [280.0, 40.0], [280.0, 140.0], [180.0, 140.0]]
BAY_OVERLAP = [[60.0, 40.0], [160.0, 40.0], [160.0, 140.0], [60.0, 140.0]]
BAY_TINY = [[20.0, 20.0], [30.0, 20.0], [30.0, 30.0], [20.0, 30.0]]

BACKGROUND = (92, 92, 92)


def default_bays() -> list[BayConfig]:
    return [
        BayConfig(id="A", name="Bay A", polygon=BAY_A),
        BayConfig(id="B", name="Bay B", polygon=BAY_B),
    ]


def _draw_bay(img: np.ndarray, polygon: list[list[float]]) -> None:
    points = np.round(np.asarray(polygon, dtype=np.float32)).astype(np.int32)
    cv2.polylines(img, [points], True, (230, 230, 230), 1, cv2.LINE_AA)


def _draw_car(img: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> None:
    """A textured, high-contrast top-down car well inside the bay polygon."""
    left, top = int(x0) + 20, int(y0) + 20
    right, bottom = int(x1) - 20, int(y1) - 20
    cv2.rectangle(img, (left, top), (right, bottom), (36, 48, 196), -1)
    cv2.rectangle(img, (left, top), (right, bottom), (238, 238, 238), 2)
    cv2.rectangle(img, (left + 10, top + 12), (right - 10, top + 30), (232, 232, 232), -1)
    cv2.rectangle(img, (left + 10, bottom - 30), (right - 10, bottom - 12), (232, 232, 232), -1)
    cv2.rectangle(img, (left + 8, top + 36), (left + 18, bottom - 36), (20, 20, 20), -1)
    cv2.rectangle(img, (right - 18, top + 36), (right - 8, bottom - 36), (20, 20, 20), -1)


def make_frame(occupied: tuple[str, ...] = ("A",)) -> np.ndarray:
    """Render the tiny test scene.  ``occupied`` lists bays containing a car."""
    img = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    img[:] = BACKGROUND
    _draw_bay(img, BAY_A)
    _draw_bay(img, BAY_B)
    boxes = {"A": (20, 40, 120, 140), "B": (180, 40, 280, 140)}
    for bay_id in occupied:
        x0, y0, x1, y1 = boxes[bay_id]
        _draw_car(img, x0, y0, x1, y1)
    return img


def make_clip(
    path: Path,
    *,
    occupied: tuple[str, ...] = ("A",),
    frames: int = 48,
    fps: float = FPS,
    size: tuple[int, int] = (WIDTH, HEIGHT),
) -> Path:
    """Write a short MJPEG AVI clip of the static test scene."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened(), "MJPEG AVI writer is required for the test suite"
    frame = make_frame(occupied)
    for _ in range(frames):
        writer.write(frame)
    writer.release()
    return path


def make_camera(
    camera_id: str = "cam",
    *,
    source_type: str = "video",
    path: str = "clip.avi",
    bays: list[BayConfig] | None = None,
    baseline_path: str | None = None,
    loop: bool = True,
    max_fps: float = FPS,
    **overrides,
) -> CameraConfig:
    data: dict = {
        "id": camera_id,
        "name": f"Test camera {camera_id}",
        "source": {
            "type": source_type,
            "path": path,
            "loop": loop,
            "max_fps": max_fps,
        },
        "bays": [b.model_dump() for b in (default_bays() if bays is None else bays)],
        "smoothing": {"alpha": 0.4, "enter_frames": 4, "exit_frames": 4, "uncertain_after": 3},
    }
    detection = dict(overrides.pop("detection", {}) or {})
    if baseline_path is not None:
        detection["baseline"] = {"path": baseline_path}
    if detection:
        data["detection"] = detection
    data.update(overrides)
    return CameraConfig.model_validate(data)


def write_app_config(
    path: Path,
    cameras: list[CameraConfig],
    default_camera: str | None = None,
) -> Path:
    config = AppConfig(
        version=1,
        default_camera=default_camera if default_camera is not None else (cameras[0].id if cameras else None),
        cameras=cameras,
    )
    save_config(path, config)
    return path


def wait_for(predicate, timeout: float = 10.0, interval: float = 0.05):
    """Poll ``predicate`` until it returns a truthy value or time runs out."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"Condition not met within {timeout}s (last value: {last!r})")


def wait_for_state(client, predicate=None, timeout: float = 10.0, path: str = "/api/state"):
    """Poll a state endpoint until ``predicate(state)`` is truthy."""
    check = predicate or (lambda state: state.get("status") in {"running", "ready", "paused", "ended"})

    def _poll():
        response = client.get(path)
        if response.status_code != 200:
            return None
        state = response.json()
        return state if check(state) else None

    return wait_for(_poll, timeout=timeout)


@pytest.fixture
def media(tmp_path: Path) -> dict[str, Path]:
    """Tiny synthetic media: baseline, empty and occupied stills, two clips."""
    directory = tmp_path / "media"
    directory.mkdir()
    baseline = write_image(directory / "baseline.png", make_frame(occupied=()))
    still_occupied = write_image(directory / "still_occupied.png", make_frame(("A",)))
    still_free = write_image(directory / "still_free.png", make_frame(()))
    clip = make_clip(directory / "clip.avi", occupied=("A",), frames=48)
    clip_free = make_clip(directory / "clip_free.avi", occupied=(), frames=24)
    return {
        "dir": directory,
        "baseline": baseline,
        "still_occupied": still_occupied,
        "still_free": still_free,
        "clip": clip,
        "clip_free": clip_free,
    }


@pytest.fixture
def api_client(tmp_path: Path, media):
    """Factory that starts a ParkSense TestClient and always shuts it down."""
    from fastapi.testclient import TestClient

    from parksense.api import create_app

    started: list[TestClient] = []
    counter = {"n": 0}

    def _make(
        cameras: list[CameraConfig],
        *,
        default_camera: str | None = None,
        data_dir: Path | None = None,
    ):
        counter["n"] += 1
        index = counter["n"]
        config_dir = tmp_path / f"config-{index}"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = write_app_config(config_dir / "cameras.yaml", cameras, default_camera)
        data = data_dir or (tmp_path / f"data-{index}")
        app = create_app(config_path=config_path, data_dir=data)
        client = TestClient(app)
        client.__enter__()
        started.append(client)
        return client, config_path, data

    yield _make

    for client in started:
        client.__exit__(None, None, None)

"""Media readers and frame source tests (actionable errors, seek, loop, stills)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import FPS, HEIGHT, WIDTH, make_frame

from parksense.config import SourceConfig
from parksense.io_utils import MediaError, encode_jpeg, read_image, write_image
from parksense.sources import ImageSource, VideoSource, make_source


# ------------------------------------------------------------- image helpers
def test_read_image_error_messages_are_actionable(tmp_path):
    with pytest.raises(MediaError) as missing:
        read_image(tmp_path / "nope.jpg")
    assert "not found" in str(missing.value).lower()

    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    with pytest.raises(MediaError) as exc:
        read_image(empty)
    assert "empty" in str(exc.value).lower()

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"this is definitely not a JPEG")
    with pytest.raises(MediaError) as exc:
        read_image(corrupt)
    assert "could not decode" in str(exc.value).lower()

    tiny = tmp_path / "tiny.png"
    ok, encoded = cv2.imencode(".png", np.zeros((20, 20, 3), dtype=np.uint8))
    assert ok
    encoded.tofile(str(tiny))
    with pytest.raises(MediaError) as exc:
        read_image(tiny)
    assert "too small" in str(exc.value).lower()


def test_write_image_creates_parents_and_roundtrips(tmp_path):
    frame = make_frame(("A",))
    png = write_image(tmp_path / "nested" / "dir" / "frame.png", frame)
    jpg = write_image(tmp_path / "nested" / "dir" / "frame.jpg", frame, quality=95)
    assert png.exists() and jpg.exists()
    loaded_png = read_image(png)
    loaded_jpg = read_image(jpg)
    assert loaded_png.shape == frame.shape and loaded_jpg.shape == frame.shape
    assert np.array_equal(loaded_png, frame), "PNG is lossless"
    assert np.abs(loaded_jpg.astype(int) - frame.astype(int)).mean() < 4.0


def test_encode_jpeg_produces_decodable_bytes():
    payload = encode_jpeg(make_frame(()), quality=80)
    assert isinstance(payload, bytes) and payload[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (HEIGHT, WIDTH, 3)


# -------------------------------------------------------------- image source
def test_image_source_is_static_and_returns_defensive_copies(media):
    source = ImageSource(media["still_occupied"])
    info = source.info()
    assert info == {
        "kind": "image",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": 1.0,
        "frame_count": 1,
        "duration_seconds": None,
        "static": True,
    }
    assert source.is_static is True
    first = source.read()
    first[:] = 0
    second = source.read()
    assert second.shape == (HEIGHT, WIDTH, 3) and second.mean() > 0
    source.restart()  # no-op
    assert source.read().shape == second.shape


def test_make_source_resolves_relative_to_config(tmp_path, media):
    config_path = tmp_path / "configs" / "cameras.yaml"
    import os

    relative = os.path.relpath(media["still_occupied"], config_path.parent).replace("\\", "/")
    source = make_source(SourceConfig(type="image", path=relative), config_path)
    assert isinstance(source, ImageSource)
    assert source.path == media["still_occupied"].resolve()
    with pytest.raises(MediaError):
        make_source(SourceConfig(type="image", path="missing.jpg"), config_path)


# -------------------------------------------------------------- video source
def write_counting_clip(path: Path, frames: int = 30, fps: float = 12.0) -> Path:
    """Clip whose frame i is a uniform grey of value 10 + 5*i (identifiable frames)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((120, 160, 3), 10 + 5 * index, dtype=np.uint8))
    writer.release()
    return path


def frame_value(frame: np.ndarray) -> int:
    return int(round(float(frame.mean())))


def test_video_info_and_sequential_read(tmp_path):
    clip = write_counting_clip(tmp_path / "count.avi", frames=30)
    source = VideoSource(clip, loop=False)
    try:
        info = source.info()
        assert info["kind"] == "video"
        assert info["width"] == 160 and info["height"] == 120
        assert info["fps"] == pytest.approx(12.0, abs=0.01)
        assert info["frame_count"] == 30
        assert info["duration_seconds"] == pytest.approx(2.5, abs=0.05)
        assert info["static"] is False
        for index in range(30):
            frame = source.read()
            assert frame is not None
            assert abs(frame_value(frame) - (10 + 5 * index)) <= 3
        assert source.read() is None, "non-looping source ends after the last frame"
        source.restart()
        first = source.read()
        assert first is not None and abs(frame_value(first) - 10) <= 3
    finally:
        source.release()


def test_video_loop_wraps_to_the_first_frame(tmp_path):
    clip = write_counting_clip(tmp_path / "loop.avi", frames=10)
    source = VideoSource(clip, loop=True)
    try:
        values = [frame_value(source.read()) for _ in range(13)]
        assert abs(values[0] - 10) <= 3
        assert abs(values[9] - 55) <= 3
        assert abs(values[10] - values[0]) <= 4, "wraps around to the start"
        assert abs(values[12] - values[2]) <= 4
    finally:
        source.release()


def test_video_seek_clamps_and_restarts(tmp_path):
    clip = write_counting_clip(tmp_path / "seek.avi", frames=30)
    source = VideoSource(clip, loop=False)
    try:
        source.seek(1.0)  # 12 fps -> frame 12 -> value 70
        frame = source.read()
        assert frame is not None and abs(frame_value(frame) - 70) <= 4
        source.seek(-5.0)
        frame = source.read()
        assert frame is not None and abs(frame_value(frame) - 10) <= 4
        source.seek(999.0)  # clamped to the last frame (index 29 -> value 155)
        frame = source.read()
        assert frame is not None and abs(frame_value(frame) - 155) <= 5
        assert source.read() is None, "after the clamped last frame the clip ends"
        source.restart()
        frame = source.read()
        assert frame is not None and abs(frame_value(frame) - 10) <= 4
    finally:
        source.release()


def test_video_source_actionable_errors(tmp_path):
    with pytest.raises(MediaError) as exc:
        VideoSource(tmp_path / "missing.mp4")
    assert "not found" in str(exc.value).lower()

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(MediaError) as exc:
        VideoSource(empty)
    assert "empty" in str(exc.value).lower()

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"\x00\x01\x02not a video" * 100)
    with pytest.raises(MediaError) as exc:
        VideoSource(corrupt)
    message = str(exc.value).lower()
    assert "could not open" in message or "no decodable frames" in message


def test_make_source_returns_video_source(tmp_path, media):
    source = make_source(
        SourceConfig(type="video", path=str(media["clip"]), loop=True, max_fps=FPS),
        tmp_path / "cameras.yaml",
    )
    try:
        assert isinstance(source, VideoSource)
        assert source.info()["width"] == WIDTH
        assert source.info()["height"] == HEIGHT
        assert source.info()["fps"] == pytest.approx(FPS, abs=0.05)
    finally:
        source.release()

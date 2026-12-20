"""Still-image and video frame sources."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import SourceConfig, resolve_path
from .io_utils import MediaError, read_image


class FrameSource(ABC):
    kind: str
    is_static: bool = False

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Return the next BGR frame, or None when the sequence has ended."""

    @abstractmethod
    def restart(self) -> None:
        """Rewind to the start."""

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """Source metadata for the dashboard."""


class ImageSource(FrameSource):
    kind = "image"
    is_static = True

    def __init__(self, path: Path):
        self.path = Path(path)
        self.fps = 1.0
        self.frame_count = 1
        self.duration_seconds: float | None = None
        self._image = read_image(self.path)

    def read(self) -> np.ndarray | None:
        return self._image.copy()

    def restart(self) -> None:
        return None

    def info(self) -> dict[str, Any]:
        height, width = self._image.shape[:2]
        return {
            "kind": "image",
            "width": int(width),
            "height": int(height),
            "fps": 1.0,
            "frame_count": 1,
            "duration_seconds": None,
            "static": True,
        }


class VideoSource(FrameSource):
    kind = "video"
    is_static = False

    def __init__(self, path: Path, loop: bool = True, expected_fps: float = 12.0):
        self.path = Path(path)
        self.loop = loop
        self.expected_fps = float(expected_fps)
        if not self.path.exists():
            raise MediaError(
                f"Video not found: {self.path}. Check source.path in the camera configuration."
            )
        if self.path.stat().st_size == 0:
            raise MediaError(f"Video file is empty (0 bytes): {self.path}")
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise MediaError(
                f"Could not open video: {self.path}. The file may be corrupt or use an "
                "unsupported codec. Re-encode it as H.264/AAC MP4 or MJPEG AVI."
            )
        reported = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(reported) or reported <= 0.0 or reported > 240.0:
            reported = self.expected_fps
            self.fps_was_estimated = True
        else:
            self.fps_was_estimated = False
        self.fps = reported
        frames = float(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        self.frame_count = int(frames) if frames > 0 else 0
        self.duration_seconds = self.frame_count / self.fps if self.frame_count else None
        self._next_index = 0
        first = self._grab()
        if first is None:
            self.cap.release()
            raise MediaError(
                f"Video opened but contains no decodable frames: {self.path}. "
                "Re-encode the file or try another clip."
            )
        height, width = first.shape[:2]
        self._size = (int(width), int(height))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._next_index = 0

    def _grab(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        if not ok or frame is None or frame.size == 0:
            return None
        return frame

    def _rewind(self) -> None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._next_index = 0

    def read(self) -> np.ndarray | None:
        frame = self._grab()
        if frame is None:
            if not self.loop:
                return None
            self._rewind()
            frame = self._grab()
            if frame is None:
                return None
        self._next_index += 1
        return frame

    def restart(self) -> None:
        self._rewind()

    def seek(self, seconds: float) -> None:
        seconds = max(0.0, float(seconds))
        target = int(round(seconds * self.fps))
        if self.frame_count:
            target = min(target, max(0, self.frame_count - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        self._next_index = target

    def info(self) -> dict[str, Any]:
        return {
            "kind": "video",
            "width": self._size[0],
            "height": self._size[1],
            "fps": round(self.fps, 3),
            "fps_was_estimated": self.fps_was_estimated,
            "frame_count": self.frame_count,
            "duration_seconds": round(self.duration_seconds, 3) if self.duration_seconds else None,
            "static": False,
        }

    def release(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


def make_source(source: SourceConfig, config_path: str | Path) -> FrameSource:
    path = resolve_path(config_path, source.path)
    if source.type == "image":
        return ImageSource(path)
    return VideoSource(path, loop=source.loop, expected_fps=source.max_fps)

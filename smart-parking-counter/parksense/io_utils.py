"""Small file helpers that behave consistently on Windows and POSIX."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class MediaError(RuntimeError):
    """A media file is missing, unreadable, empty or unsupported."""


def read_image(path: str | Path) -> np.ndarray:
    """Read a colour image, supporting non-ASCII Windows paths."""
    file_path = Path(path)
    if not file_path.exists():
        raise MediaError(
            f"Image not found: {file_path}. Check the source path in the camera configuration."
        )
    if file_path.stat().st_size == 0:
        raise MediaError(f"Image file is empty (0 bytes): {file_path}")
    try:
        buffer = np.fromfile(str(file_path), dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except Exception as exc:  # pragma: no cover - defensive wrapper
        raise MediaError(f"Could not read image {file_path}: {exc}") from exc
    if image is None or image.size == 0:
        raise MediaError(
            f"Could not decode image: {file_path}. It may be corrupt or not a supported format "
            "(use JPEG, PNG or BMP)."
        )
    height, width = image.shape[:2]
    if width < 64 or height < 48:
        raise MediaError(f"Image is too small ({width}x{height}): {file_path}")
    return image


def write_image(path: str | Path, image: np.ndarray, quality: int = 92) -> Path:
    """Write an image as JPEG/PNG based on suffix and return the path."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = file_path.suffix.lower() or ".jpg"
    params: list[int] = []
    if suffix in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif suffix == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 4]
    ok, encoded = cv2.imencode(suffix, image, params)
    if not ok:
        raise MediaError(f"Could not encode image for {file_path}")
    encoded.tofile(str(file_path))
    return file_path


def encode_jpeg(image: np.ndarray, quality: int = 85) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise MediaError("Could not encode JPEG frame")
    return encoded.tobytes()

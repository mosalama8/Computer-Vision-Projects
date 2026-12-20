"""Image loading helpers.  OpenCV applies EXIF orientation when decoding, so phone photos
taken in portrait load upright."""
from __future__ import annotations

from pathlib import Path
from typing import List, Union

import cv2
import numpy as np

from .models import ImageLoadError

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_SIDE_PX = 300


def load_image(src: Union[str, Path, bytes, np.ndarray]) -> np.ndarray:
    """Return an 8-bit BGR image from a path, encoded bytes or an array."""
    if isinstance(src, np.ndarray):
        img = src
    elif isinstance(src, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
    else:
        p = Path(src)
        if not p.is_file():
            raise ImageLoadError(f"Image not found: {p}")
        if p.suffix.lower() in {".heic", ".heif"}:
            raise ImageLoadError(f"{p.name}: HEIC is not supported; export the photo as JPG/PNG first.")
        data = np.fromfile(str(p), np.uint8)       # also works for non-ASCII paths
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ImageLoadError("The file could not be decoded as an image.")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if min(img.shape[:2]) < MIN_SIDE_PX:
        raise ImageLoadError(f"Image is too small ({img.shape[1]}x{img.shape[0]}px); "
                             f"need at least {MIN_SIDE_PX}px on the short side.")
    return img


def list_images(folder: Union[str, Path]) -> List[Path]:
    p = Path(folder)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise ImageLoadError(f"Not a file or folder: {p}")
    return sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS and not f.name.startswith("."))

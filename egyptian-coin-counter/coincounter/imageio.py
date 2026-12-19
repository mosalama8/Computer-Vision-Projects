"""Image loading and validation."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Union

import cv2
import numpy as np

from .config import QualityConfig
from .models import ImageLoadError, Issue

_HINT_FORMATS = "JPEG, PNG, BMP, TIFF or WebP"


def load_image(source: Union[str, Path, bytes]) -> np.ndarray:
    """Load an image as an 8-bit BGR array.

    EXIF orientation is applied by OpenCV's decoder.  Raises ImageLoadError
    with an actionable message on any failure.
    """
    if isinstance(source, (bytes, bytearray)):
        buf = np.frombuffer(source, dtype=np.uint8)
        if buf.size == 0:
            raise ImageLoadError("The uploaded file is empty.")
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        name = "uploaded file"
    else:
        path = Path(source)
        if not path.is_file():
            raise ImageLoadError(f"Image file not found: {path}")
        data = np.fromfile(str(path), dtype=np.uint8)  # handles non-ASCII paths
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        name = path.name
    if img is None:
        raise ImageLoadError(
            f"Could not decode {name}. Supported formats: {_HINT_FORMATS}. "
            "HEIC/HEIF photos (common on iPhones) must be converted to JPEG/PNG first."
        )
    return img


def validate_image(img: np.ndarray, cfg: QualityConfig) -> List[Issue]:
    """Hard-fail on unusable images; return soft warnings for questionable ones."""
    if img is None or not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        raise ImageLoadError("Expected a 3-channel colour image.")
    h, w = img.shape[:2]
    if min(h, w) < cfg.min_dimension_px:
        raise ImageLoadError(
            f"Image is too small ({w}x{h}px). Need at least {cfg.min_dimension_px}px on the "
            "short side for reliable circle detection; use a higher-resolution photo."
        )
    if h * w > cfg.max_pixels:
        raise ImageLoadError(f"Image is too large ({w}x{h}px). Downscale it first.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = _shrink(gray, 800)
    issues: List[Issue] = []
    if float(small.std()) < cfg.low_contrast_std:
        raise ImageLoadError(
            "The image is almost uniform (very low contrast) - there is nothing to detect. "
            "Check exposure and that coins are actually in frame."
        )
    lap_var = float(cv2.Laplacian(small, cv2.CV_64F).var())
    if lap_var < cfg.blur_warn_below:
        issues.append(Issue(
            "possibly_blurry", "warning",
            f"Image may be out of focus (sharpness score {lap_var:.1f} < "
            f"{cfg.blur_warn_below:g}; heuristic). Blurry edges make radii less accurate.",
        ))
    if h > w:
        issues.append(Issue(
            "portrait_orientation", "info",
            "Image is in portrait orientation; this is fine, just noting it.",
        ))
    return issues


def _shrink(gray: np.ndarray, max_dim: int) -> np.ndarray:
    scale = max_dim / max(gray.shape)
    if scale >= 1:
        return gray
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def image_size(img: np.ndarray) -> Tuple[int, int]:
    return img.shape[1], img.shape[0]

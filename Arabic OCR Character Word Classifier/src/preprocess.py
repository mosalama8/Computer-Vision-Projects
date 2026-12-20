"""Classical preprocessing: grey conversion, binarisation, skew estimation, glyph normalisation."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

SIZE = 32


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    return img


def ensure_light_background(img: np.ndarray) -> np.ndarray:
    """float32 image in [0,1] with a LIGHT background and dark ink.
    The minority class after Otsu is assumed to be the ink (strokes cover less area than paper)."""
    a = img.astype(np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    a8 = np.clip(a * 255, 0, 255).astype(np.uint8)
    if a8.max() == a8.min():
        return a
    t, _ = cv2.threshold(a8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (a8 > t).mean() < 0.5:        # bright pixels are the minority -> bright ink on a dark background
        a = 1.0 - a
    return a


def binarize(gray: np.ndarray, method: str = "sauvola", window: Optional[int] = None, k: float = 0.2) -> np.ndarray:
    """Return an ink mask (uint8, 255 = ink). Methods: otsu | adaptive | sauvola.

    Sauvola's local threshold  T = mean * (1 + k * (std / R - 1))  copes with uneven lighting
    and stains that defeat a single global (Otsu) threshold; very dark pixels are also kept (hybrid)."""
    g = gray
    if method == "otsu":
        _, m = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return m
    win = window or max(15, (int(min(g.shape[:2]) / 20) | 1))
    win = win | 1
    if method == "adaptive":
        return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, win, 10)
    if method == "sauvola":
        f = g.astype(np.float32)
        mean = cv2.boxFilter(f, -1, (win, win), borderType=cv2.BORDER_REFLECT)
        sq = cv2.boxFilter(f * f, -1, (win, win), borderType=cv2.BORDER_REFLECT)
        std = np.sqrt(np.maximum(sq - mean * mean, 0))
        thr = mean * (1 + k * (std / 128.0 - 1))
        local = f < thr
        # Sauvola alone leaves thick, uniformly dark strokes hollow (the window sees no contrast inside
        # them). Pixels that are VERY dark compared with the page's global Otsu threshold are ink anyway.
        t_otsu, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return ((local | (f < 0.5 * t_otsu)) * 255).astype(np.uint8)
    raise ValueError("method must be otsu, adaptive or sauvola")


def rotate(img: np.ndarray, angle: float, border: int = 0) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_NEAREST if img.dtype == np.uint8 else cv2.INTER_LINEAR,
                          borderValue=border)


def estimate_skew(ink: np.ndarray, max_angle: float = 8.0, step: float = 0.5) -> float:
    """Skew angle (degrees) that makes the horizontal ink profile sharpest (text lines line up).
    Returns 0 when no angle is clearly better than none."""
    scale = 400.0 / max(ink.shape[:2])
    small = cv2.resize(ink, None, fx=min(scale, 1.0), fy=min(scale, 1.0), interpolation=cv2.INTER_AREA).astype(np.float32)
    base = float(np.var(small.sum(axis=1)))
    best_angle, best = 0.0, base
    for a in np.arange(-max_angle, max_angle + 1e-9, step):
        v = float(np.var(rotate(small, a).sum(axis=1)))
        if v > best:
            best_angle, best = float(a), v
    return best_angle if best > 1.05 * base else 0.0


def normalize_glyph(img: np.ndarray, size: int = SIZE, margin: int = 3) -> np.ndarray:
    """Canonical glyph: float32 (size, size) in [0,1], light background (1.0), dark ink, the character
    cropped tight, centred, aspect ratio preserved. The SAME function prepares training images and
    segmented characters at inference time, so the model never sees a train/serve mismatch."""
    a = ensure_light_background(img)
    a8 = np.clip(a * 255, 0, 255).astype(np.uint8)
    out = np.ones((size, size), np.float32)
    if a8.max() == a8.min():
        return out
    _, ink = cv2.threshold(a8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(ink)
    if len(ys) == 0:
        return out
    crop = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    lo, hi = np.percentile(crop, 1), np.percentile(crop, 99)
    crop = np.clip((crop - lo) / max(hi - lo, 1e-6), 0, 1)
    h, w = crop.shape
    side = max(h, w)
    sq = np.ones((side, side), np.float32)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
    inner = size - 2 * margin
    sq = cv2.resize(sq, (inner, inner), interpolation=cv2.INTER_AREA if side >= inner else cv2.INTER_LINEAR)
    out[margin:margin + inner, margin:margin + inner] = sq
    return out

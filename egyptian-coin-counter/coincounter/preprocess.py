"""Preprocessing: grayscale, optional downscale/CLAHE/median, Gaussian blur."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import PreprocessConfig


@dataclass
class Prepared:
    gray_full: np.ndarray    # original-resolution grayscale (unblurred)
    gray_detect: np.ndarray  # blurred (and maybe downscaled) image for Hough
    scale: float             # detect_px = scale * original_px  (<= 1)


def prepare(bgr: np.ndarray, cfg: PreprocessConfig) -> Prepared:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    scale = 1.0
    work = gray
    if cfg.max_dimension and max(gray.shape) > cfg.max_dimension:
        scale = cfg.max_dimension / float(max(gray.shape))
        work = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    if cfg.use_clahe:
        clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(8, 8))
        work = clahe.apply(work)

    if cfg.median_kernel:
        work = cv2.medianBlur(work, cfg.median_kernel)

    k = cfg.blur_kernel
    blurred = cv2.GaussianBlur(work, (k, k), cfg.blur_sigma)
    return Prepared(gray_full=gray, gray_detect=blurred, scale=scale)

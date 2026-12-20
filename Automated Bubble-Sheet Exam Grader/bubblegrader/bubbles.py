"""Bubble stage: ink image, printed-bubble detection, grid snapping, fill ratios."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Hashable, Optional, Tuple

import cv2
import numpy as np

from .config import BubbleConfig
from .layout import mm_to_px

Key = Hashable
Point = Tuple[float, float]


def _odd(n: float) -> int:
    n = int(round(n))
    return n if n % 2 else n + 1


def make_ink(gray: np.ndarray, bcfg: BubbleConfig, d_px: float) -> np.ndarray:
    """Binary image, 255 where the paper is locally darker than its surroundings (ink/pencil)."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    block = _odd(max(15, bcfg.block_mult * d_px))
    return cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                 block, bcfg.adaptive_c)


def detect_bubble_centres(ink: np.ndarray, bcfg: BubbleConfig, d_px: float) -> np.ndarray:
    """Centres (N,2) of blob contours that look like a bubble (printed ring or filled disc)."""
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, hier = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cnts = [c for c, hh in zip(cnts, hier[0]) if hh[3] == -1] if hier is not None else []
    nominal = math.pi * (d_px / 2) ** 2
    out = []
    for c in cnts:
        a = cv2.contourArea(c)
        if not (bcfg.area_min_frac * nominal <= a <= bcfg.area_max_frac * nominal):
            continue
        per = cv2.arcLength(c, True)
        if per <= 0 or 4 * math.pi * a / (per * per) < bcfg.min_circularity:
            continue
        m = cv2.moments(c)
        if m["m00"] > 0:
            out.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    return np.array(out, np.float32).reshape(-1, 2)


@dataclass
class Located:
    positions: Dict[Key, Point]
    matched_fraction: float
    shift: Tuple[float, float]
    shift_px: float
    n_detected: int


def locate_grid(expected: Dict[Key, Point], centres: np.ndarray, d_px: float, bcfg: BubbleConfig) -> Located:
    """Refine expected bubble positions using the printed bubbles actually seen.

    1. Median displacement to the nearest detected bubble gives a global shift.
    2. Each bubble then snaps to a detected centre within ``snap_tolerance_frac`` x diameter;
       otherwise it keeps its (shifted) expected position.
    """
    keys = list(expected)
    exp = np.array([expected[k] for k in keys], np.float32)
    if len(centres) == 0:
        return Located(dict(expected), 0.0, (0.0, 0.0), 0.0, 0)
    dist = np.linalg.norm(exp[:, None, :] - centres[None, :, :], axis=2)
    nn = dist.argmin(axis=1)
    nn_d = dist[np.arange(len(exp)), nn]
    near = nn_d <= 0.75 * d_px
    if near.sum() >= 5:
        disp = centres[nn[near]] - exp[near]
        shift = np.median(disp, axis=0)
    else:
        shift = np.zeros(2, np.float32)
    exp_s = exp + shift
    dist2 = np.linalg.norm(exp_s[:, None, :] - centres[None, :, :], axis=2)
    nn2 = dist2.argmin(axis=1)
    nn2_d = dist2[np.arange(len(exp_s)), nn2]
    ok = nn2_d <= bcfg.snap_tolerance_frac * d_px
    final = np.where(ok[:, None], centres[nn2], exp_s)
    pos = {k: (float(p[0]), float(p[1])) for k, p in zip(keys, final)}
    return Located(pos, float(ok.mean()), (float(shift[0]), float(shift[1])), float(np.linalg.norm(shift)),
                   len(centres))


def fill_ratios(ink: np.ndarray, positions: Dict[Key, Point], d_px: float, inner_frac: float) -> Dict[Key, float]:
    """Fraction of ink pixels inside the inner disc of each bubble (0 = empty, 1 = solid)."""
    r = max(2.0, inner_frac * d_px / 2)
    ri = int(math.ceil(r))
    yy, xx = np.mgrid[-ri: ri + 1, -ri: ri + 1]
    mask = (xx ** 2 + yy ** 2) <= r * r
    n = float(mask.sum())
    pad = ri + 2
    padded = np.pad(ink, pad, mode="constant", constant_values=0)
    out: Dict[Key, float] = {}
    for k, (x, y) in positions.items():
        cx, cy = int(round(x)) + pad, int(round(y)) + pad
        patch = padded[cy - ri: cy + ri + 1, cx - ri: cx + ri + 1] > 0
        out[k] = float((patch & mask).sum() / n)
    return out


def bubble_diameter_px(layout, dpi: int) -> float:
    return mm_to_px(layout.bubble_diameter_mm, dpi)

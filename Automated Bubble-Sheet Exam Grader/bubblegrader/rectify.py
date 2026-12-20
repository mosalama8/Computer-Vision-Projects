"""Locate the four corner markers and warp the photo to a canonical, upright page."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .layout import array_px, canonical_size, expected_aspect, marker_centres_mm
from .models import Flag, Registration, RegistrationError


@dataclass
class Rectified:
    gray: np.ndarray
    color: np.ndarray
    H: np.ndarray                       # source pixels -> canonical pixels
    registration: Registration
    flags: List[Flag] = field(default_factory=list)


def _odd(n: float) -> int:
    n = int(round(n))
    return n if n % 2 else n + 1


def _candidates_at(img: np.ndarray, cfg: Config, block_frac: float) -> List[Dict]:
    R = cfg.rectify
    h, w = img.shape[:2]
    s = min(1.0, R.detect_max_dim / max(h, w))
    small = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    long_side = max(gray.shape[:2])
    block = _odd(max(31, block_frac * long_side))
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block,
                               R.marker_adaptive_c)
    # RETR_CCOMP + parent == -1: outer boundary of every blob, including blobs that sit inside a
    # hole of a bigger blob (e.g. the markers inside the bright page-edge frame).
    cnts, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c, hh in zip(cnts, hier[0]) if hh[3] == -1] if hier is not None else []
    lo, hi = R.min_side_frac * long_side, R.max_side_frac * long_side
    out: List[Dict] = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < lo * lo:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) <= 0:
            continue
        side = math.sqrt(rw * rh)
        if not (lo <= side <= hi):
            continue
        extent = area / (rw * rh)
        hull_area = max(cv2.contourArea(cv2.convexHull(c)), 1e-6)
        solidity = area / hull_area
        aspect = max(rw, rh) / min(rw, rh)
        if extent < R.min_extent or solidity < R.min_solidity or aspect > R.max_aspect:
            continue
        m = cv2.moments(c)
        if m["m00"] <= 0:
            continue
        out.append({"c": (m["m10"] / m["m00"] / s, m["m01"] / m["m00"] / s), "side": side / s,
                    "quality": extent * solidity / aspect, "area": area})
    return out


def _candidates(img: np.ndarray, cfg: Config) -> List[Dict]:
    """Union of candidates from two threshold window sizes (a large and a small one), de-duplicated.
    Two windows make detection more robust to shadows that merge a marker with dark surroundings."""
    R = cfg.rectify
    merged: List[Dict] = []
    for frac in (R.marker_block_frac, R.marker_block_frac * 0.4):
        for c in _candidates_at(img, cfg, frac):
            if not any(np.hypot(c["c"][0] - m["c"][0], c["c"][1] - m["c"][1]) < 0.5 * m["side"] for m in merged):
                merged.append(c)
    merged.sort(key=lambda d: d["quality"] * d["area"], reverse=True)
    return merged[:22]


def _angle_err(p_prev, p, p_next) -> float:
    a = np.subtract(p_prev, p)
    b = np.subtract(p_next, p)
    cosang = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return abs(math.degrees(math.acos(max(-1.0, min(1.0, cosang)))) - 90.0)


def find_quads(img: np.ndarray, cfg: Config, top: int = 4) -> List[np.ndarray]:
    """Best ``top`` marker quads (TL big, TR, BR, BL; source pixels), best first."""
    R, L = cfg.rectify, cfg.layout
    cands = _candidates(img, cfg)
    if len(cands) < 4:
        return []
    span_w = L.page_w_mm - 2 * L.marker_inset_mm
    exp_small = L.marker_mm / span_w
    exp_big = L.marker_big_mm / span_w
    exp_asp = expected_aspect(L)
    found: List[Tuple[float, List]] = []
    n = len(cands)
    for bi in range(n):
        big = cands[bi]
        rest = [i for i in range(n) if i != bi]
        for trio in combinations(rest, 3):
            sides = [cands[i]["side"] for i in trio]
            if max(sides) / min(sides) > 1.9:
                continue
            ratio = big["side"] / float(np.median(sides))
            if not (R.big_marker_ratio_min <= ratio <= R.big_marker_ratio_max):
                continue
            pts = [big["c"]] + [cands[i]["c"] for i in trio]
            cen = np.mean(pts, axis=0)
            a0 = math.atan2(pts[0][1] - cen[1], pts[0][0] - cen[0])
            others = sorted(pts[1:], key=lambda p: (math.atan2(p[1] - cen[1], p[0] - cen[0]) - a0) % (2 * math.pi))
            quad = [pts[0]] + others                         # clockwise from the big marker
            if not cv2.isContourConvex(np.array(quad, np.float32).reshape(-1, 1, 2)):
                continue
            angs = [_angle_err(quad[i - 1], quad[i], quad[(i + 1) % 4]) for i in range(4)]
            if max(angs) > 35:
                continue
            d = lambda a, b: float(np.hypot(quad[a][0] - quad[b][0], quad[a][1] - quad[b][1]))   # noqa: E731
            width, height = (d(0, 1) + d(3, 2)) / 2, (d(0, 3) + d(1, 2)) / 2
            if height <= 0:
                continue
            asp_err = abs((width / height) / exp_asp - 1)
            if asp_err > R.max_aspect_error:
                continue
            # marker sizes relative to the quad must resemble the design
            if not (0.5 * exp_big <= big["side"] / width <= 2 * exp_big):
                continue
            if any(not (0.5 * exp_small <= cands[i]["side"] / width <= 2 * exp_small) for i in trio):
                continue
            score = float(np.mean(angs)) / 90 + asp_err + (max(sides) / min(sides) - 1)
            found.append((score, quad))
    found.sort(key=lambda t: t[0])
    out: List[np.ndarray] = []
    for _, quad in found:
        q = np.array(quad, np.float32)
        if all(np.abs(q - o).max() > 5 for o in out):          # skip near-duplicates
            out.append(q)
        if len(out) >= top:
            break
    return out


def find_markers(img: np.ndarray, cfg: Config) -> Optional[np.ndarray]:
    """Best marker quad or None."""
    quads = find_quads(img, cfg, 1)
    return quads[0] if quads else None


def rectify(img: np.ndarray, cfg: Config, quad: Optional[np.ndarray] = None) -> Rectified:
    """Warp ``img`` to the canonical page.  Raises RegistrationError with actionable advice."""
    L, R = cfg.layout, cfg.rectify
    if quad is None:
        quad = find_markers(img, cfg)
    if quad is None:
        raise RegistrationError(
            "Could not find the 4 corner markers. Make sure all four black squares are fully visible, "
            "unobscured and not cut off, the page fills most of the photo, and the photo is in focus.")
    span_w = L.page_w_mm - 2 * L.marker_inset_mm
    span_h = L.page_h_mm - 2 * L.marker_inset_mm
    e = lambda a, b: float(np.hypot(*(quad[a] - quad[b])))      # noqa: E731
    src_ppm = float(np.mean([e(0, 1) / span_w, e(3, 2) / span_w, e(0, 3) / span_h, e(1, 2) / span_h]))
    flags: List[Flag] = []
    if src_ppm < R.min_source_px_per_mm:
        raise RegistrationError(
            f"Photo resolution is too low ({src_ppm:.1f} px/mm on the page; need >= {R.min_source_px_per_mm}). "
            "Move closer or use a higher-resolution photo/scan.")
    if src_ppm < R.warn_source_px_per_mm:
        flags.append(Flag("low_resolution", "warning",
                          f"Low photo resolution ({src_ppm:.1f} px/mm); light marks may be misread."))

    target_ppm = R.work_dpi / 25.4
    work = img
    q = quad.copy()
    if src_ppm > 1.5 * target_ppm:                  # avoid aliasing when shrinking a big photo
        f = 1.5 * target_ppm / src_ppm
        work = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        q = q * f
    dst = array_px(marker_centres_mm(L), R.work_dpi)
    H = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    w, h = canonical_size(L, R.work_dpi)
    color = cv2.warpPerspective(work, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    rot = math.degrees(math.atan2(quad[1][1] - quad[0][1], quad[1][0] - quad[0][0]))
    reg = Registration(found=True, px_per_mm_source=round(src_ppm, 2),
                       marker_centres=[[round(float(x), 1), round(float(y), 1)] for x, y in quad],
                       rotation_deg=round(rot, 1))
    return Rectified(gray=gray, color=color, H=H, registration=reg, flags=flags)

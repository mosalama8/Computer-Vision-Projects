"""Radius/diameter-based denomination binning with confidence reporting.

The confidence value is a HEURISTIC SCORE in [0, 1], not a calibrated
probability.  It combines:

* fit  = 1 - |measured - nominal| / tolerance        (0 outside tolerance)
* sep  = min(1, (gap to 2nd-best candidate) / ambiguity_margin)

confidence = fit * sep, then multiplied by penalties for overlap / frame edge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from .config import ClassifyConfig, Denomination
from .models import Circle


@dataclass
class Classification:
    denomination: Optional[Denomination]
    status: str
    confidence: float
    candidates: List[Dict[str, Any]]
    flags: List[str]


def classify_diameter(
    diameter_mm: float,
    denominations: Sequence[Denomination],
    cfg: ClassifyConfig,
    color_hsv: Optional[Sequence[float]] = None,
    appearance: Optional[str] = None,
) -> Classification:
    enabled = [d for d in denominations if d.enabled]
    use_app = bool(
        cfg.use_appearance and appearance is not None and any(d.appearance for d in enabled)
    )
    flags: List[str] = []
    if use_app:
        pool = [d for d in enabled if d.appearance == appearance]
        flags.append(f"appearance_{appearance}")
        if not pool:
            return Classification(None, "unclassified", 0.0, [],
                                  flags + ["appearance_matches_no_denomination"])
    else:
        pool = enabled
    usable = [d for d in pool if d.diameter_mm]
    if not usable:
        if use_app and len(pool) == 1:   # identified by appearance alone (no size measured yet)
            return Classification(pool[0], "classified_by_appearance",
                                  cfg.appearance_only_confidence, [],
                                  flags + ["appearance_only_no_diameter_configured"])
        return Classification(
            None, "unclassified", 0.0, [], flags + ["no_denomination_diameters_configured"]
        )

    scored = []
    for d in usable:
        tol = d.tolerance_mm or cfg.tolerance_mm_default
        scored.append({"den": d, "diff": abs(diameter_mm - d.diameter_mm), "tol": tol})
    scored.sort(key=lambda s: s["diff"])
    cands = [
        {"id": s["den"].id, "label": s["den"].label,
         "diff_mm": round(float(s["diff"]), 3), "tolerance_mm": s["tol"]}
        for s in scored[:3]
    ]

    best = scored[0]
    if best["diff"] > best["tol"]:
        why = "size_mismatch_for_appearance" if use_app else "outside_all_tolerances"
        return Classification(None, "unclassified", 0.0, cands, flags + [why])

    fit = max(0.0, 1.0 - best["diff"] / best["tol"])
    status = "classified"
    chosen = best["den"]
    sep = 1.0

    if len(scored) > 1:
        second = scored[1]
        gap = second["diff"] - best["diff"]
        sep = min(1.0, gap / cfg.ambiguity_margin_mm)
        plausible = second["diff"] <= second["tol"] + cfg.ambiguity_margin_mm
        if gap < cfg.ambiguity_margin_mm and plausible:
            status = "ambiguous"
            flags.append("close_to_other_denomination")
            if cfg.use_color and color_hsv is not None:
                picked = _color_tiebreak(scored, color_hsv, cfg)
                if picked is not None:
                    chosen = picked
                    status = "classified_by_color"
                    flags.append("color_tiebreak_unvalidated")

    confidence = fit * sep
    if status == "classified_by_color":
        confidence = min(max(confidence, 0.3), cfg.color_confidence_cap)
    return Classification(chosen, status, float(confidence), cands, flags)


def _color_tiebreak(scored, hsv, cfg: ClassifyConfig) -> Optional[Denomination]:
    """Pick among near-equal-diameter candidates by HSV distance (UNVALIDATED)."""
    best_gap = scored[0]["diff"]
    group = [s for s in scored if s["diff"] - best_gap < cfg.ambiguity_margin_mm
             and s["diff"] <= s["tol"] + cfg.ambiguity_margin_mm]
    if len(group) < 2 or any(s["den"].color_hsv is None for s in group):
        return None
    dists = [(color_distance(hsv, s["den"].color_hsv), s["den"]) for s in group]
    dists.sort(key=lambda t: t[0])
    if dists[0][0] > cfg.color_max_distance:
        return None
    if len(dists) > 1 and dists[1][0] - dists[0][0] < 5.0:
        return None  # colours are not distinguishable either
    return dists[0][1]


def color_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Weighted HSV distance (hue is circular in OpenCV's 0-179 range)."""
    dh = abs(a[0] - b[0])
    dh = min(dh, 180.0 - dh)
    return float(np.sqrt((2.0 * dh) ** 2 + (0.5 * (a[1] - b[1])) ** 2 + (0.25 * (a[2] - b[2])) ** 2))


def mean_hsv(bgr: np.ndarray, c: Circle, inner: float = 0.35, outer: float = 0.8) -> Optional[List[float]]:
    """Median HSV inside an annulus of the coin (avoids rim and centre glare)."""
    h, w = bgr.shape[:2]
    x0, x1 = int(max(0, c.x - c.r)), int(min(w, c.x + c.r + 1))
    y0, y1 = int(max(0, c.y - c.r)), int(min(h, c.y + c.r + 1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    patch = bgr[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - c.x, yy - c.y)
    mask = (d >= inner * c.r) & (d <= outer * c.r)
    if mask.sum() < 20:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[mask]
    return [float(np.median(hsv[:, i])) for i in range(3)]

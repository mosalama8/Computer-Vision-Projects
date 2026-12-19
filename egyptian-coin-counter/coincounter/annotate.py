"""Draw detections, labels, confidence and the reference object on the image."""
from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from .models import CoinResult, PipelineResult

# BGR palette, cycled per denomination id.
_PALETTE = [
    (80, 175, 76), (255, 144, 30), (180, 105, 255), (0, 200, 255),
    (200, 200, 0), (60, 100, 255), (160, 160, 160), (130, 0, 75),
]
_AMBIGUOUS = (0, 140, 255)   # orange
_UNKNOWN = (40, 40, 220)     # red
_REFERENCE = (255, 200, 0)   # cyan-ish


def annotate(bgr: np.ndarray, result: PipelineResult) -> np.ndarray:
    out = bgr.copy()
    h, w = out.shape[:2]
    unit = max(1.0, max(h, w) / 1000.0)   # scales line widths and fonts
    thick = max(2, int(round(2 * unit)))
    font_scale = 0.55 * unit
    colours: Dict[str, tuple] = {}

    cal = result.calibration
    if cal.reference_polygon:
        pts = np.array(cal.reference_polygon, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, _REFERENCE, thick + 1, cv2.LINE_AA)
        _label(out, f"REF {cal.px_per_mm:.2f} px/mm", int(pts[:, 0, 0].min()),
               int(pts[:, 0, 1].min()) - 6, _REFERENCE, font_scale, thick)
    if cal.reference_circle:
        c = cal.reference_circle
        cv2.circle(out, (int(c.x), int(c.y)), int(c.r), _REFERENCE, thick + 1, cv2.LINE_AA)
        _label(out, f"REF {cal.px_per_mm:.2f} px/mm", int(c.x - c.r), int(c.y - c.r) - 6,
               _REFERENCE, font_scale, thick)

    for coin in result.coins:
        colour = _colour_for(coin, colours)
        centre = (int(round(coin.x)), int(round(coin.y)))
        cv2.circle(out, centre, int(round(coin.radius_px)), colour, thick, cv2.LINE_AA)
        cv2.circle(out, centre, max(2, thick), colour, -1, cv2.LINE_AA)
        if coin.status == "uncalibrated":
            text = f"#{coin.id} {coin.diameter_px:.0f}px"
        elif coin.denomination_id is None:
            text = f"#{coin.id} ? {coin.diameter_mm:.1f}mm"
        else:
            mark = ("~" if coin.status in ("ambiguous", "classified_by_color")
                    else "*" if coin.status == "classified_by_appearance" else "")
            text = f"#{coin.id} {coin.label}{mark} {coin.confidence:.0%}"
        _label(out, text, centre[0] - int(coin.radius_px),
               centre[1] - int(coin.radius_px) - 6, colour, font_scale, thick)
    return out


def _colour_for(coin: CoinResult, cache: Dict[str, tuple]) -> tuple:
    if coin.denomination_id is None:
        return _UNKNOWN
    if coin.status in ("ambiguous", "classified_by_color", "classified_by_appearance"):
        return _AMBIGUOUS
    if coin.denomination_id not in cache:
        cache[coin.denomination_id] = _PALETTE[len(cache) % len(_PALETTE)]
    return cache[coin.denomination_id]


def _label(img, text, x, y, colour, scale, thick):
    h, w = img.shape[:2]
    t = max(1, thick // 2)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
    x = int(min(max(2, x), max(2, w - tw - 2)))
    y = int(min(max(th + 2, y), h - base - 2))
    # Outline = same-thickness copies at offsets (glyph spacing depends on thickness in
    # OpenCV, so a thicker outline pass would drift away from the coloured pass).
    o = max(1, t)
    for dx in (-o, 0, o):
        for dy in (-o, 0, o):
            if dx or dy:
                cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale,
                            (0, 0, 0), t, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, t, cv2.LINE_AA)

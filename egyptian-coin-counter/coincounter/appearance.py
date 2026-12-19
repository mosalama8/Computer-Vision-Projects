"""Optional appearance check: gold-coloured / silver-coloured / bimetallic / holed.

Why: size alone may not separate denominations once photo-to-photo scale noise is
considered (on one real test photo, 1-pound and 50-piastre diameters overlapped).
Colour *structure* (is the rim saturated? the centre?) and "is there a hole?" are far
more distinctive.

Evidence level: thresholds were read off 4 real phone photos (15 coins with known labels in
one, ~6 holed coins across the others).  Absolute saturation differed ~2x between a cool-lit
and a warm-lit photo, so the rules are SCENE-RELATIVE:
  * bimetal  : rim_sat / centre_sat is low (silver rim, coloured centre)
  * gold     : plain coin whose centre saturation is >= half of the scene's strongest colour
  * silver   : plain coin well below that
Known limits: needs at least one gold-coloured coin in the photo as the colour reference
(a silver-only photo under warm light will be mislabelled); glare breaks it; unvalidated
beyond those photos - re-check with scripts/validate.py.

Features (OpenCV HSV, S in 0-255):
  rim_sat     median saturation on the outer band (0.82-0.95 of radius)
  centre_sat  median saturation on the inner disc (< 0.45 of radius)
  hole_dist   Lab distance between the coin centre and the local paper colour
              (a hole shows the paper, so the distance is ~0)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .config import ClassifyConfig
from .models import Circle

KINDS = ("gold", "silver", "bimetal", "holed")


@dataclass
class Appearance:
    kind: Optional[str]          # one of KINDS, or None if it could not be measured
    rim_sat: Optional[float] = None
    centre_sat: Optional[float] = None
    hole_dist: Optional[float] = None


def _band(hsv: np.ndarray, c: Circle, lo: float, hi: float) -> Optional[np.ndarray]:
    h, w = hsv.shape[:2]
    x0, x1 = int(max(0, c.x - c.r)), int(min(w, c.x + c.r + 1))
    y0, y1 = int(max(0, c.y - c.r)), int(min(h, c.y + c.r + 1))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - c.x, yy - c.y) / c.r
    m = (d >= lo) & (d <= hi)
    if m.sum() < 20:
        return None
    return hsv[y0:y1, x0:x1][m]


def measure_appearance(
    bgr: np.ndarray, circles: Sequence[Circle], cfg: ClassifyConfig
) -> List[Appearance]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = bgr.shape[:2]

    free = np.ones((h, w), np.uint8)             # 1 where there is no coin
    for c in circles:
        cv2.circle(free, (int(c.x), int(c.y)), int(c.r * 1.25), 0, -1)
    free_b = free.astype(bool)
    global_bg = np.median(lab[free_b], axis=0) if free_b.sum() > 200 else None

    raw = []   # per coin: (rim_s, ctr_s, hole_d) or None
    for c in circles:
        rim, ctr = _band(hsv, c, 0.82, 0.95), _band(hsv, c, 0.0, 0.45)
        if rim is None or ctr is None:
            raw.append(None)
            continue
        rim_s, ctr_s = float(np.median(rim[:, 1])), float(np.median(ctr[:, 1]))

        # local paper colour from nearby coin-free pixels
        R = int(c.r * 2.2)
        y0, y1 = max(0, int(c.y) - R), min(h, int(c.y) + R)
        x0, x1 = max(0, int(c.x) - R), min(w, int(c.x) + R)
        win = free_b[y0:y1, x0:x1]
        bg = np.median(lab[y0:y1, x0:x1][win], axis=0) if win.sum() > 200 else global_bg
        hole_d = None
        if bg is not None:
            rr = max(2, int(0.12 * c.r))
            patch = lab[int(c.y) - rr:int(c.y) + rr + 1, int(c.x) - rr:int(c.x) + rr + 1]
            if patch.size:
                hole_d = float(np.linalg.norm(np.median(patch.reshape(-1, 3), axis=0) - bg))
        raw.append((rim_s, ctr_s, hole_d))

    # Scene colour reference: strongly coloured centres (gold) among non-holed coins.
    cands = [r[1] for r in raw if r is not None
             and not (r[2] is not None and r[2] < cfg.hole_dist_max)]
    scene_ref = float(np.percentile(cands, 90)) if cands else 0.0

    out: List[Appearance] = []
    for r in raw:
        if r is None:
            out.append(Appearance(None))
            continue
        rim_s, ctr_s, hole_d = r
        if hole_d is not None and hole_d < cfg.hole_dist_max:
            kind = "holed"
        elif rim_s / max(ctr_s, 1.0) < cfg.bimetal_ratio_max and ctr_s >= 0.3 * scene_ref:
            kind = "bimetal"
        elif scene_ref < cfg.scene_sat_floor:
            kind = "silver"
        elif ctr_s >= cfg.plain_sat_rel_min * scene_ref:
            kind = "gold"
        else:
            kind = "silver"
        out.append(Appearance(kind, rim_s, ctr_s, hole_d))
    return out


def describe(app: Appearance) -> Dict[str, Optional[float]]:
    return {"kind": app.kind, "rim_sat": app.rim_sat, "centre_sat": app.centre_sat,
            "hole_dist": app.hole_dist}

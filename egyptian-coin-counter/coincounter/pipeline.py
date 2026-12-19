"""End-to-end pipeline orchestration.

load -> validate -> preprocess -> HoughCircles -> calibrate -> classify -> summarise

``CoinPipeline.process`` never raises for expected problems (bad calibration,
no coins ...): it returns a PipelineResult whose ``status`` and ``issues``
explain what happened.  Only truly unusable images raise ImageLoadError.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import List

import numpy as np

from .appearance import describe, measure_appearance
from .calibration import calibrate, point_in_polygon
from .classify import classify_diameter, mean_hsv
from .config import Config
from .detect import (
    complete_outer_ring, detect_circles, drop_concentric, edge_support, refine_circle,
)
from .imageio import validate_image
from .models import (
    Calibration, CalibrationError, Circle, CoinResult, Issue, PipelineResult,
)
from .preprocess import prepare
from .summary import build_summary


class CoinPipeline:
    def __init__(self, config: Config):
        self.cfg = config

    # ------------------------------------------------------------------ #
    def process(self, bgr: np.ndarray, source: str = "") -> PipelineResult:
        cfg = self.cfg
        issues: List[Issue] = list(validate_image(bgr, cfg.quality))  # may raise
        h, w = bgr.shape[:2]

        prep = prepare(bgr, cfg.preprocess)
        circles = detect_circles(prep, cfg.hough)
        n_raw = len(circles)

        # 1) drop circles that are not backed by a real edge (printing, gaps, texture)
        hc = cfg.hough
        n_weak = 0
        if hc.min_edge_support > 0:
            kept = [c for c in circles
                    if edge_support(prep.gray_full, c, hc.edge_grad_min) >= hc.min_edge_support]
            n_weak = len(circles) - len(kept)
            circles = kept
        # 2) bimetallic coins: move from the inner disc to the outer rim when one exists
        n_ring = 0
        completed: set = set()
        if hc.complete_outer_ring:
            grown = [complete_outer_ring(prep.gray_full, c, hc) for c in circles]
            completed = {(g.x, g.y, g.r) for g, c in zip(grown, circles) if g.r != c.r}
            n_ring = len(completed)
            circles = drop_concentric(grown)
        # 3) optional edge-fit refinement. Circles moved onto an outer ring get a narrow search
        #    window so the fit cannot snap back onto the strong inner-disc edge.
        if hc.refine_radius:
            narrow = replace(hc, refine_search_frac=min(hc.refine_search_frac, 0.08))
            circles = [refine_circle(prep.gray_full, c, narrow if (c.x, c.y, c.r) in completed else hc)
                       for c in circles]
        if n_weak:
            issues.append(Issue(
                "weak_circles_removed", "info",
                f"Removed {n_weak} detected circle(s) with weak edge support (likely printing, "
                "texture or gaps between coins). Tune hough.min_edge_support if a real coin "
                "was dropped."))
        if n_ring:
            issues.append(Issue(
                "outer_ring_used", "info",
                f"{n_ring} circle(s) were found on an inner disc and moved to the coin's outer "
                "rim (typical of bimetallic coins)."))

        def finish(status, cal, coins, excluded=0):
            summary = build_summary(coins, cfg)
            return PipelineResult(
                source=source, image_width=w, image_height=h, status=status,
                calibration=cal, coins=coins, summary=summary, issues=issues,
                n_raw_circles=n_raw, n_excluded_circles=excluded,
                config_used=cfg.to_dict(),
            )

        if not circles:
            issues.append(Issue(
                "no_circles", "error",
                "No circles were detected. Try lowering hough.param2 (more sensitive), "
                "widening hough.min_radius_frac/max_radius_frac so they bracket your coins' "
                "radius, checking focus/lighting, or using a plainer background.",
            ))
            cal = Calibration(mode=cfg.reference.mode, ok=False)
            return finish("failed", cal, [])
        if len(circles) >= cfg.hough.max_circles:
            issues.append(Issue(
                "too_many_circles", "warning",
                f"Reached the hough.max_circles cap ({cfg.hough.max_circles}); many detections "
                "usually mean param2 is too low or the background is textured.",
            ))

        # ---- calibration ------------------------------------------------
        try:
            cal = calibrate(prep.gray_full, circles, cfg.reference)
            issues.extend(cal.issues)
        except CalibrationError as exc:
            cal = Calibration(mode=cfg.reference.mode, ok=False)
            issues.append(Issue("calibration_failed", "error", str(exc)))

        # ---- split reference vs coin circles ----------------------------
        coin_circles: List[Circle] = []
        excluded = 0
        for i, c in enumerate(circles):
            if cal.reference_circle_index is not None and i == cal.reference_circle_index:
                excluded += 1
                continue
            if point_in_polygon(c.x, c.y, cal.reference_polygon):
                excluded += 1  # e.g. printed logos on a bank card
                continue
            coin_circles.append(c)
        if excluded and cal.mode == "rectangle":
            issues.append(Issue(
                "excluded_inside_reference", "info",
                f"Ignored {excluded} circle-like feature(s) lying on the reference object.",
            ))

        if not coin_circles:
            issues.append(Issue(
                "no_coins", "error",
                "Circles were found but none remain after removing the reference object. "
                "Check that coins are in frame and that hough radius limits suit them.",
            ))
            return finish("failed", cal, [], excluded)

        # ---- overlap / edge flags --------------------------------------
        overlap = _overlap_flags(coin_circles, cfg.classify.overlap_ratio)
        edge = [
            (c.x - c.r < 0 or c.y - c.r < 0 or c.x + c.r > w or c.y + c.r > h)
            for c in coin_circles
        ]

        apps = (measure_appearance(bgr, coin_circles, cfg.classify)
                if cfg.classify.use_appearance else [None] * len(coin_circles))

        # ---- classify ---------------------------------------------------
        coins: List[CoinResult] = []
        for i, c in enumerate(coin_circles):
            flags: List[str] = []
            d_px = 2.0 * c.r
            d_mm = d_px / cal.px_per_mm if cal.ok and cal.px_per_mm else None
            hsv = mean_hsv(bgr, c) if cfg.classify.use_color else None

            if d_mm is None:
                res = CoinResult(
                    id=i + 1, x=c.x, y=c.y, radius_px=c.r, diameter_px=d_px,
                    diameter_mm=None, denomination_id=None, label="?", value=None,
                    confidence=0.0, status="uncalibrated", flags=["no_scale"],
                    color_hsv=hsv, appearance=apps[i].kind if apps[i] else None,
                    appearance_features=describe(apps[i]) if apps[i] else {},
                )
            else:
                cl = classify_diameter(d_mm, cfg.denominations, cfg.classify, hsv,
                                       apps[i].kind if apps[i] else None)
                den = cl.denomination
                conf = cl.confidence
                flags.extend(cl.flags)
                if overlap[i]:
                    flags.append("possible_overlap")
                    conf *= cfg.classify.overlap_confidence_penalty
                if edge[i]:
                    flags.append("touches_image_border")
                    conf *= cfg.classify.edge_confidence_penalty
                res = CoinResult(
                    id=i + 1, x=c.x, y=c.y, radius_px=c.r, diameter_px=d_px,
                    diameter_mm=d_mm,
                    denomination_id=den.id if den else None,
                    label=den.label if den else "?",
                    value=den.value if den else None,
                    confidence=conf, status=cl.status, candidates=cl.candidates,
                    flags=flags, color_hsv=hsv, appearance=apps[i].kind if apps[i] else None,
                    appearance_features=describe(apps[i]) if apps[i] else {},
                )
            coins.append(res)

        issues.extend(_coin_issues(coins, cfg, cal))
        status = "ok"
        if not cal.ok or any(c.status in ("unclassified", "uncalibrated") for c in coins):
            status = "partial"
        return finish(status, cal, coins, excluded)


# --------------------------------------------------------------------------- #
def _overlap_flags(circles: List[Circle], ratio: float) -> List[bool]:
    flags = [False] * len(circles)
    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            a, b = circles[i], circles[j]
            if math.hypot(a.x - b.x, a.y - b.y) < ratio * (a.r + b.r):
                flags[i] = flags[j] = True
    return flags


def _coin_issues(coins: List[CoinResult], cfg: Config, cal: Calibration) -> List[Issue]:
    out: List[Issue] = []
    if not cal.ok:
        out.append(Issue(
            "uncalibrated", "error",
            f"{len(coins)} coin(s) detected but they cannot be measured or classified "
            "without a valid scale. Fix the calibration issue above.",
        ))
        return out
    if not any(d.enabled and d.diameter_mm for d in cfg.denominations):
        out.append(Issue(
            "no_denominations", "warning",
            "No denomination has a diameter_mm configured, so coins are measured but not "
            "classified. Use the measured diameters (mm) to fill in the denominations table - "
            "see README 'Adding denominations'.",
        ))
        return out

    n_over = sum("possible_overlap" in c.flags for c in coins)
    n_edge = sum("touches_image_border" in c.flags for c in coins)
    n_amb = sum(c.status == "ambiguous" for c in coins)
    n_col = sum(c.status == "classified_by_color" for c in coins)
    n_app = sum(c.status == "classified_by_appearance" for c in coins)
    n_unc = sum(c.status == "unclassified" for c in coins)
    n_low = sum(
        c.denomination_id is not None and c.confidence < cfg.classify.min_confidence_warn
        for c in coins
    )
    if n_over:
        out.append(Issue("overlap", "warning",
                         f"{n_over} coin(s) appear to overlap or touch; their measured radii "
                         "(and the count) may be wrong. Spread the coins apart and re-shoot."))
    if n_edge:
        out.append(Issue("border", "warning",
                         f"{n_edge} coin(s) touch the image border and may be cut off."))
    if n_amb:
        out.append(Issue("ambiguous", "warning",
                         f"{n_amb} coin(s) are closer to two denominations than the "
                         f"{cfg.classify.ambiguity_margin_mm:g} mm ambiguity margin. "
                         + ("They are counted as their nearest denomination - verify them."
                            if cfg.classify.count_ambiguous else "They are excluded from totals.")))
    if n_col:
        out.append(Issue("color_used", "warning",
                         f"{n_col} coin(s) were separated by colour only. The colour check is "
                         "an unvalidated stretch feature - verify these coins manually."))
    if n_app:
        out.append(Issue("appearance_only", "warning",
                         f"{n_app} coin(s) were identified by appearance only (no diameter is "
                         "configured for their denomination). Measure that denomination "
                         "(see README) to enable the size check."))
    if cfg.classify.use_appearance:
        out.append(Issue("appearance_unvalidated", "info",
                         "Appearance check is ON. Its thresholds are unvalidated beyond a few "
                         "test photos - verify results by eye."))
    if n_unc:
        out.append(Issue("unclassified", "warning",
                         f"{n_unc} coin(s) fall outside every denomination's tolerance and are "
                         "NOT in the total. They may be foreign/unlisted coins, mis-measured "
                         "circles, or the scale may be off."))
    if n_low:
        out.append(Issue("low_confidence", "info",
                         f"{n_low} classified coin(s) have confidence below "
                         f"{cfg.classify.min_confidence_warn:g}."))
    return out

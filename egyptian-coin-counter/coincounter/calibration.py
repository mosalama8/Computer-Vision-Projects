"""Scale calibration from a reference object (rectangle, circle, or manual)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .config import CircleRef, RectangleRef, ReferenceConfig, RulerRef
from .models import Calibration, CalibrationError, Circle, Issue

_WORK_MAX_DIM = 2000


def calibrate(
    gray_full: np.ndarray, circles: List[Circle], cfg: ReferenceConfig
) -> Calibration:
    """Return a Calibration, or raise CalibrationError with a helpful message."""
    if cfg.mode == "manual":
        return _manual(cfg)
    if cfg.mode == "rectangle":
        return _rectangle(gray_full, cfg.rectangle)
    if cfg.mode == "circle":
        return _circle(circles, cfg.circle)
    if cfg.mode == "ruler":
        return _ruler(gray_full, cfg.ruler)
    raise CalibrationError(f"Unknown reference mode '{cfg.mode}'.")


# --------------------------------------------------------------------------- #
def _manual(cfg: ReferenceConfig) -> Calibration:
    if not cfg.manual_px_per_mm:
        raise CalibrationError(
            "Manual calibration selected but reference.manual_px_per_mm is not set."
        )
    return Calibration(
        mode="manual", ok=True, px_per_mm=float(cfg.manual_px_per_mm),
        reference_description=f"manual scale: {cfg.manual_px_per_mm:g} px/mm",
        issues=[Issue(
            "manual_scale", "info",
            "Using a fixed manual scale. Results are only valid if every photo is taken "
            "with the same camera, zoom and distance.",
        )],
    )


# --------------------------------------------------------------------------- #
def _circle(circles: List[Circle], ref: CircleRef) -> Calibration:
    if not ref.diameter_mm:
        raise CalibrationError(
            "Circular reference selected but reference.circle.diameter_mm is not set."
        )
    if not circles:
        raise CalibrationError("No circles detected, so the circular reference cannot be found.")

    keys = {
        "largest": lambda c: -c.r, "smallest": lambda c: c.r,
        "leftmost": lambda c: c.x, "rightmost": lambda c: -c.x,
        "topmost": lambda c: c.y, "bottommost": lambda c: -c.y,
    }
    order = sorted(range(len(circles)), key=lambda i: keys[ref.selector](circles[i]))
    idx = order[0]
    chosen = circles[idx]
    issues: List[Issue] = []
    if ref.selector in ("largest", "smallest") and len(order) > 1:
        other = circles[order[1]]
        if abs(other.r - chosen.r) / chosen.r < 0.05:
            issues.append(Issue(
                "ambiguous_reference_circle", "warning",
                f"Reference chosen as the {ref.selector} circle, but another circle is within "
                "5% of its size - the reference may be mis-identified. Place the reference "
                "object clearly apart in size, or use rectangle/manual calibration.",
            ))
    px_per_mm = 2.0 * chosen.r / ref.diameter_mm
    return Calibration(
        mode="circle", ok=True, px_per_mm=float(px_per_mm),
        reference_description=(
            f"circular reference ({ref.selector} circle), {ref.diameter_mm:g} mm diameter"
        ),
        reference_circle=chosen, reference_circle_index=idx,
        details={"reference_radius_px": chosen.r, "selector": ref.selector},
        issues=issues,
    )


# --------------------------------------------------------------------------- #
def _rectangle(gray_full: np.ndarray, ref: RectangleRef) -> Calibration:
    if not ref.width_mm or not ref.height_mm:
        raise CalibrationError(
            "Rectangular reference selected but reference.rectangle.width_mm/height_mm "
            "are not set. Enter the real dimensions of your reference object."
        )
    long_mm, short_mm = max(ref.width_mm, ref.height_mm), min(ref.width_mm, ref.height_mm)

    cands = _rect_candidates(gray_full, ref, long_mm / short_mm)
    if not cands:
        raise CalibrationError(
            f"No {long_mm:g} x {short_mm:g} mm rectangle found. Make sure the whole reference "
            "object is visible, lies flat, contrasts with the background and is photographed "
            "from directly above (aspect tolerance: "
            f"{ref.aspect_tolerance:.0%}). You can also loosen reference.rectangle.* settings "
            "or switch to manual calibration."
        )
    if len(cands) > 1 and cands[0]["score"] - cands[1]["score"] < 0.02:
        raise CalibrationError(
            f"{len(cands)} different rectangles match the reference's shape; cannot tell which "
            "is the reference. Remove other rectangular objects from the frame or tighten "
            "reference.rectangle.aspect_tolerance."
        )

    best = cands[0]
    long_px, short_px = best["long_px"], best["short_px"]
    s_long, s_short = long_px / long_mm, short_px / short_mm
    px_per_mm = 0.5 * (s_long + s_short)
    disagreement = abs(s_long - s_short) / px_per_mm

    issues: List[Issue] = []
    if disagreement > ref.scale_disagreement_warn:
        issues.append(Issue(
            "scale_disagreement", "warning",
            f"Scale from the reference's long side ({s_long:.3f} px/mm) and short side "
            f"({s_short:.3f} px/mm) differ by {disagreement:.1%}. The camera may be tilted, "
            "the object may be bent, or the configured dimensions may be wrong.",
        ))
    return Calibration(
        mode="rectangle", ok=True, px_per_mm=float(px_per_mm),
        reference_description=f"rectangular reference {long_mm:g} x {short_mm:g} mm",
        reference_polygon=best["corners"],
        details={
            "long_side_px": long_px, "short_side_px": short_px,
            "px_per_mm_long": s_long, "px_per_mm_short": s_short,
            "side_disagreement": disagreement,
            "rectangularity": best["rectangularity"],
            "found_by": best["method"], "n_candidates": len(cands),
        },
        issues=issues,
    )


def _rect_candidates(
    gray_full: np.ndarray, ref: RectangleRef, expected_aspect: float
) -> List[Dict[str, Any]]:
    scale = min(1.0, _WORK_MAX_DIM / max(gray_full.shape))
    gray = gray_full if scale == 1.0 else cv2.resize(
        gray_full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    area_img = float(gray.shape[0] * gray.shape[1])

    masks = []
    med = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(0, 0.66 * med)), int(min(255, max(60, 1.33 * med))))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    masks.append(("canny", edges))
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(("otsu", otsu))
    masks.append(("otsu_inv", 255 - otsu))

    found: List[Dict[str, Any]] = []
    for name, mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            frac = area / area_img
            if frac < ref.min_area_frac or frac > ref.max_area_frac:
                continue
            (cx, cy), (w, h), _ang = cv2.minAreaRect(cnt)
            if min(w, h) <= 0:
                continue
            rectangularity = area / (w * h)
            if rectangularity < ref.min_rectangularity:
                continue
            aspect = max(w, h) / min(w, h)
            rel_err = abs(aspect - expected_aspect) / expected_aspect
            if rel_err > ref.aspect_tolerance:
                continue
            box = cv2.boxPoints(cv2.minAreaRect(cnt)) / scale
            found.append({
                "score": float(rectangularity - rel_err),
                "rectangularity": float(rectangularity),
                "aspect_error": float(rel_err),
                "long_px": float(max(w, h) / scale),
                "short_px": float(min(w, h) / scale),
                "corners": [[float(px), float(py)] for px, py in box],
                "center": (cx / scale, cy / scale),
                "method": name,
            })

    # De-duplicate the same object found by several masks.
    found.sort(key=lambda d: -d["score"])
    unique: List[Dict[str, Any]] = []
    for cand in found:
        dup = any(
            np.hypot(cand["center"][0] - u["center"][0], cand["center"][1] - u["center"][1])
            < 0.25 * u["short_px"]
            for u in unique
        )
        if not dup:
            unique.append(cand)
    return unique


def point_in_polygon(x: float, y: float, polygon: Optional[List[List[float]]]) -> bool:
    if not polygon:
        return False
    cnt = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0


# --------------------------------------------------------------------------- #
# Ruler: scale from the spacing of regular tick marks
# --------------------------------------------------------------------------- #
def _ruler(gray_full: np.ndarray, ref: RulerRef) -> Calibration:
    cands = _elongated_candidates(gray_full, ref)
    if not cands:
        raise CalibrationError(
            "No ruler found. The ruler must be fully visible, lie flat, contrast with the "
            f"background and be at least {ref.min_aspect:g}x longer than wide. You can also "
            "use rectangle/manual calibration instead."
        )
    if len(cands) > 1 and cands[1]["area"] > 0.6 * cands[0]["area"]:
        raise CalibrationError(
            "More than one long, thin rectangle found; cannot tell which is the ruler. "
            "Remove other long objects (pens, phones, edges of paper) from the frame."
        )
    best = cands[0]
    patch = _upright_patch(gray_full, best)
    period_px, info = _tick_period(patch, ref)
    px_per_mm = period_px / ref.tick_mm
    issues: List[Issue] = []
    if info["strip_disagreement"] > ref.tilt_warn:
        issues.append(Issue(
            "scale_varies_along_ruler", "warning",
            f"The scale varies by {info['strip_disagreement']:.1%} along the ruler "
            f"(sections read {', '.join(f'{p / ref.tick_mm:.2f}' for p in info['section_periods_px'])} "
            "px/mm). The camera is probably tilted, so coins in different parts of the frame are "
            "measured with up to about half that error. Shoot straight down, with the phone "
            "parallel to the table, for more reliable sizes."))
    return Calibration(
        mode="ruler", ok=True, px_per_mm=float(px_per_mm),
        reference_description=f"ruler, tick spacing {ref.tick_mm:g} mm = {period_px:.3f} px",
        reference_polygon=best["corners"],
        details={**info, "tick_period_px": period_px, "ruler_length_px": best["long_px"],
                 "ruler_width_px": best["short_px"]},
        issues=issues,
    )


def _elongated_candidates(gray_full: np.ndarray, ref: RulerRef) -> List[Dict[str, Any]]:
    scale = min(1.0, _WORK_MAX_DIM / max(gray_full.shape))
    gray = gray_full if scale == 1.0 else cv2.resize(
        gray_full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    area_img = float(gray.shape[0] * gray.shape[1])
    med = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(0, 0.66 * med)), int(min(255, max(60, 1.33 * med))))
    edges = cv2.morphologyEx(cv2.dilate(edges, np.ones((3, 3), np.uint8)),
                             cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    found: List[Dict[str, Any]] = []
    for mask in (edges, otsu, 255 - otsu):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (ref.min_area_frac <= area / area_img <= ref.max_area_frac):
                continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (w, h), _ = rect
            # Hull area: a translucent ruler's mask has holes, so raw contour area is too small.
            if min(w, h) <= 0 or cv2.contourArea(cv2.convexHull(cnt)) / (w * h) < ref.min_rectangularity:
                continue
            if max(w, h) / min(w, h) < ref.min_aspect:
                continue
            box = cv2.boxPoints(rect) / scale
            found.append({
                "area": area, "rect": ((cx / scale, cy / scale), (w / scale, h / scale), rect[2]),
                "corners": [[float(x), float(y)] for x, y in box],
                "long_px": float(max(w, h) / scale), "short_px": float(min(w, h) / scale),
                "center": (cx / scale, cy / scale),
            })
    found.sort(key=lambda d: -d["area"])
    unique: List[Dict[str, Any]] = []
    for cand in found:
        if not any(np.hypot(cand["center"][0] - u["center"][0], cand["center"][1] - u["center"][1])
                   < 0.25 * u["short_px"] for u in unique):
            unique.append(cand)
    return unique


def _upright_patch(gray_full: np.ndarray, cand: Dict[str, Any]) -> np.ndarray:
    """Rotate/crop so the ruler's long axis is vertical (full resolution, no resampling blur)."""
    (cx, cy), (w, h), _ = cand["rect"]
    box = np.array(cand["corners"], dtype=np.float32)
    e = box[1] - box[0], box[2] - box[1]
    long_e = e[0] if np.linalg.norm(e[0]) >= np.linalg.norm(e[1]) else e[1]
    theta = np.degrees(np.arctan2(long_e[1], long_e[0]))
    L, W = int(round(max(w, h))), int(round(min(w, h)))
    best = None
    for phi in (theta - 90.0, 90.0 - theta):
        M = cv2.getRotationMatrix2D((cx, cy), phi, 1.0)
        pts = cv2.transform(box.reshape(-1, 1, 2), M).reshape(-1, 2)
        ext = pts.max(axis=0) - pts.min(axis=0)
        if best is None or ext[1] - ext[0] > best[0]:
            best = (ext[1] - ext[0], M, phi)
    phi = best[2]
    pad = L
    big = cv2.copyMakeBorder(gray_full, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    M2 = cv2.getRotationMatrix2D((cx + pad, cy + pad), phi, 1.0)
    rot = cv2.warpAffine(big, M2, (big.shape[1], big.shape[0]), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    x0, y0 = int(round(cx + pad - W / 2)), int(round(cy + pad - L / 2))
    return rot[max(0, y0):y0 + L, max(0, x0):x0 + W]


def _period_of(prof: np.ndarray, ref: RulerRef):
    """Dominant period (px) of a 1-D tick profile, its power and signal ratio; None if flat."""
    k = 41
    prof = prof - np.convolve(prof, np.ones(k) / k, mode="same")
    prof = prof[k // 2:-(k // 2)]
    if prof.size < 64:
        return None
    n = prof.size
    pad_n = n * 8
    spec = np.abs(np.fft.rfft(prof * np.hanning(n), pad_n)) ** 2
    freq = np.fft.rfftfreq(pad_n)
    idx = np.where((freq >= 1.0 / ref.max_tick_px) & (freq <= 1.0 / ref.min_tick_px))[0]
    if idx.size == 0:
        return None
    i = idx[np.argmax(spec[idx])]
    d = 0.0
    if 0 < i < len(spec) - 1:                           # parabolic refinement on log power
        y0, y1, y2 = np.log(spec[i - 1:i + 2] + 1e-12)
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    f = freq[i] + d * (freq[1] - freq[0])
    return 1.0 / f, float(spec[i]), float(spec[i] / (np.median(spec[idx]) + 1e-12))


def _tick_period(patch: np.ndarray, ref: RulerRef):
    """Find the strip carrying the tick marks, then verify the spacing in 3 sections."""
    H, W = patch.shape
    if H < 150 or W < 8:
        raise CalibrationError("The detected ruler is too small in the image to read its ticks.")
    margin = int(0.03 * H)
    body = patch[margin:H - margin]
    edges = np.linspace(0, W, 9).astype(int)           # 8 strips across the ruler's width
    best = None
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 2:
            continue
        r = _period_of(body[:, a:b].astype(np.float64).mean(axis=1), ref)
        if r and (best is None or r[1] > best[1][1]):
            best = ((a, b), r)
    if best is None or best[1][2] < ref.min_peak_ratio:
        raise CalibrationError(
            "No regular tick marks were found on the ruler. Make sure it is in focus and "
            "photographed from above so its graduations are visible."
        )
    (a, b), (_, _, ratio) = best
    col = body[:, a:b].astype(np.float64).mean(axis=1)
    third = col.size // 3
    seg = [_period_of(col[i * third:(i + 1) * third if i < 2 else col.size], ref) for i in range(3)]
    if any(x is None or x[2] < ref.min_peak_ratio for x in seg):
        raise CalibrationError(
            "The ruler's tick marks are not clearly visible along its whole length (blur, glare "
            "or a partly hidden ruler). Re-shoot with the full ruler in focus."
        )
    periods = np.array([x[0] for x in seg])
    med = float(np.median(periods))
    spread = float((periods.max() - periods.min()) / med)
    if spread > ref.max_disagreement:
        raise CalibrationError(
            f"Tick spacing is inconsistent along the ruler ({spread:.1%} spread), so the scale "
            "is ambiguous (e.g. mm and cm marks confused). Use a sharper photo, or set "
            "reference.ruler.tick_mm / min_tick_px / max_tick_px to match your ruler."
        )
    return med, {"tick_strip_x": [int(a), int(b)], "section_periods_px": [float(x) for x in periods],
                 "strip_disagreement": spread, "tick_signal_ratio": ratio}

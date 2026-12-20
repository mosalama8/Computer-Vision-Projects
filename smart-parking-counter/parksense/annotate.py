"""Draw polished, readable bay overlays and a compact HUD on frames."""

from __future__ import annotations

from datetime import UTC, datetime

import cv2
import numpy as np

from .detector import FrameResult

STATE_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "occupied": (68, 68, 239),    # #EF4444 coral red
    "free": (126, 208, 45),       # #2DD07E mint green
    "uncertain": (66, 180, 245),  # #F5B442 amber
    "disabled": (140, 140, 140),
}
STATE_SHORT = {"occupied": "OCC", "free": "FREE", "uncertain": "UNC"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _parse_time(timestamp: str) -> str:
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).strftime("%H:%M:%S UTC")
    except Exception:
        return timestamp[:8]


def _text_size(text: str, scale: float, thickness: int) -> tuple[int, int, int]:
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    return width, height, baseline


def _safe_put(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    height, width = image.shape[:2]
    text_w, text_h, _ = _text_size(text, scale, thickness)
    x = max(2, min(int(x), width - text_w - 2))
    y = max(text_h + 2, min(int(y), height - 2))
    cv2.putText(image, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def _put_pill(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    scale: float,
    accent: tuple[int, int, int],
    opacity: float = 0.84,
) -> None:
    thickness = 1
    text_w, text_h, baseline = _text_size(text, scale, thickness)
    pad_x, pad_y, bar = 8, 5, 4
    box_w = text_w + pad_x * 2 + bar
    box_h = text_h + baseline + pad_y * 2
    height, width = image.shape[:2]
    x = max(2, min(x, width - box_w - 2))
    y = max(2, min(y, height - box_h - 2))
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), (18, 22, 30), -1)
    cv2.rectangle(overlay, (x, y), (x + bar, y + box_h), accent, -1)
    cv2.addWeighted(overlay, opacity, image, 1.0 - opacity, 0, image)
    cv2.putText(
        image,
        text,
        (x + bar + pad_x, y + pad_y + text_h),
        FONT,
        scale,
        (245, 247, 250),
        thickness,
        cv2.LINE_AA,
    )


def _fit_text(text: str, scale: float, max_width: int, min_scale: float = 0.32) -> tuple[str, float]:
    """Shrink text (and finally truncate) until it fits max_width pixels."""
    while scale > min_scale and _text_size(text, scale, 1)[0] > max_width:
        scale = max(min_scale, scale * 0.92)
    if _text_size(text, scale, 1)[0] <= max_width:
        return text, scale
    trimmed = text
    while len(trimmed) > 4:
        trimmed = trimmed[:-1]
        candidate = trimmed.rstrip() + "..."
        if _text_size(candidate, scale, 1)[0] <= max_width:
            return candidate, scale
    return trimmed, scale


def _segments_width(segments: list[tuple[str, tuple[int, int, int]]], scale: float) -> int:
    return sum(_text_size(text, scale, 1)[0] for text, _ in segments)


def _draw_segments(
    image: np.ndarray,
    segments: list[tuple[str, tuple[int, int, int]]],
    x: int,
    y: int,
    scale: float,
) -> int:
    cursor = int(x)
    for text, color in segments:
        cv2.putText(image, text, (cursor, int(y)), FONT, scale, color, 1, cv2.LINE_AA)
        cursor += _text_size(text, scale, 1)[0]
    return cursor


def _hud(
    image: np.ndarray,
    result: FrameResult,
    camera_name: str,
    synthetic: bool,
    width_px: int,
    height_px: int,
) -> None:
    """Two-line status bar: title + mode/time on top, colour-coded counts below."""
    bar_h = max(44, int(round(height_px * 0.084)))
    top = height_px - bar_h
    overlay = image.copy()
    cv2.rectangle(overlay, (0, top), (width_px, height_px), (10, 14, 21), -1)
    cv2.rectangle(overlay, (0, top), (width_px, top + 1), (64, 76, 94), -1)
    cv2.addWeighted(overlay, 0.86, image, 0.14, 0, image)

    scale = max(0.40, min(0.60, width_px / 1600.0))
    pad = max(10, int(round(width_px * 0.014)))
    line1 = top + int(round(bar_h * 0.43))
    line2 = height_px - max(7, int(round(bar_h * 0.17)))

    # Right side: mode and UTC timestamp (top line).
    mode = "STILL" if result.mode == "image" else "VIDEO"
    right = f"{mode}  ·  {_parse_time(result.timestamp)}"
    right_scale = max(0.34, scale * 0.84)
    max_right = int(width_px * 0.40)
    while right_scale > 0.30 and _text_size(right, right_scale, 1)[0] > max_right:
        right_scale = max(0.30, right_scale * 0.92)
    right_w = _text_size(right, right_scale, 1)[0]
    right_x = width_px - pad - right_w
    cv2.putText(image, right, (int(right_x), line1), FONT, right_scale, (182, 194, 210), 1, cv2.LINE_AA)

    # Left side: camera name (+ synthetic marker), shrunk to the space left of the timestamp.
    title = camera_name + ("  ·  SYNTHETIC DEMO" if synthetic else "")
    title_max = max(40, right_x - pad - 16 - pad)
    title, title_scale = _fit_text(title, scale, title_max, min_scale=0.34)
    cv2.putText(image, title, (int(pad), line1), FONT, title_scale, (228, 234, 242), 1, cv2.LINE_AA)

    # Second line: colour-coded counts, shrunk/dropped to fit the frame width.
    occ = result.occupancy
    col_occ, col_free, col_unc = (113, 113, 248), (128, 222, 74), (36, 191, 251)
    col_sep, col_total = (112, 125, 144), (168, 155, 148)
    entries: list[tuple[str, tuple[int, int, int]]] = [
        (f"{occ['occupied']} occupied", col_occ),
        ("  ·  ", col_sep),
        (f"{occ['free']} free", col_free),
        ("  ·  ", col_sep),
        (f"{occ['uncertain']} uncertain", col_unc),
        ("  ·  ", col_sep),
        (f"{occ['occupied']} of {occ['total']} bays occupied", col_total),
    ]
    sum_scale = max(0.38, scale * 0.82)
    max_sum = width_px - pad * 2
    while sum_scale > 0.34 and _segments_width(entries, sum_scale) > max_sum:
        sum_scale = max(0.34, sum_scale * 0.93)
    if _segments_width(entries, sum_scale) > max_sum:
        entries = entries[:5]  # drop the "x of y bays occupied" tail first
        while sum_scale > 0.30 and _segments_width(entries, sum_scale) > max_sum:
            sum_scale = max(0.30, sum_scale * 0.93)
    if _segments_width(entries, sum_scale) > max_sum:
        entries = entries[:3]  # keep occupied + free counts
        while sum_scale > 0.28 and _segments_width(entries, sum_scale) > max_sum:
            sum_scale = max(0.28, sum_scale * 0.93)
    _draw_segments(image, entries, pad, line2, sum_scale)


def draw_annotation(
    frame: np.ndarray,
    result: FrameResult,
    polygons: dict[str, list[list[float]]],
    camera_name: str = "Parking camera",
    synthetic: bool = False,
    show_hud: bool = True,
) -> np.ndarray:
    """Return a new BGR image with bay overlays and a status HUD."""
    image = frame.copy()
    height, width = image.shape[:2]
    overlay = image.copy()
    line_width = max(2, int(round(width / 520.0)))
    font_scale = max(0.40, min(0.62, width / 1600.0))

    for bay in result.bays:
        polygon = polygons.get(bay.bay_id)
        if not polygon:
            continue
        points = np.round(np.asarray(polygon, dtype=np.float32)).astype(np.int32)
        color = STATE_COLORS_BGR.get(bay.state, STATE_COLORS_BGR["uncertain"])
        cv2.fillPoly(overlay, [points], color)
    cv2.addWeighted(overlay, 0.20, image, 0.80, 0, image)

    for bay in result.bays:
        polygon = polygons.get(bay.bay_id)
        if not polygon:
            continue
        points_float = np.asarray(polygon, dtype=np.float32)
        points = np.round(points_float).astype(np.int32)
        color = STATE_COLORS_BGR.get(bay.state, STATE_COLORS_BGR["uncertain"])
        cv2.polylines(image, [points], True, color, line_width, cv2.LINE_AA)

        min_x, min_y = points_float[:, 0].min(), points_float[:, 1].min()
        max_x, max_y = points_float[:, 0].max(), points_float[:, 1].max()
        confidence = int(round(float(bay.confidence) * 100))
        label = f"{bay.name} {STATE_SHORT.get(bay.state, 'UNC')} {confidence}%"
        text_w, text_h, baseline = _text_size(label, font_scale, 1)
        box_w = text_w + 20
        box_h = text_h + baseline + 10
        x = int(min_x) + 4
        y = int(min_y) + 4
        if box_w > (max_x - min_x) - 4:
            x = int(min_x)
        if y + box_h > max_y and int(min_y) - box_h - 2 >= 2:
            y = int(min_y) - box_h - 2
        _put_pill(image, label, x, y, font_scale, color)

    if show_hud:
        _hud(image, result, camera_name, synthetic, width, height)
    if not result.bays:
        message = "No parking bays configured — open Calibrate to draw them"
        text_w = _text_size(message, 0.7, 2)[0]
        _safe_put(image, message, (width - text_w) // 2, height // 2, 0.7, (240, 240, 240), 2)
    return image

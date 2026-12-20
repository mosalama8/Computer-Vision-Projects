"""Polygon and mask helpers shared by detection, calibration and evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import cv2
import numpy as np

Point = Sequence[float]
Polygon = Sequence[Sequence[float]]


def polygon_area(polygon: Polygon) -> float:
    """Absolute shoelace area in square pixels."""
    if len(polygon) < 3:
        return 0.0
    total = 0.0
    for index, point in enumerate(polygon):
        nxt = polygon[(index + 1) % len(polygon)]
        total += float(point[0]) * float(nxt[1]) - float(nxt[0]) * float(point[1])
    return abs(total) / 2.0


def polygon_bbox(polygon: Polygon) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_to_int(polygon: Polygon) -> np.ndarray:
    return np.round(np.asarray(polygon, dtype=np.float32)).astype(np.int32)


def polygon_mask(
    shape: tuple[int, int],
    polygon: Polygon,
    erode_px: int = 0,
) -> np.ndarray:
    """Rasterise a polygon to a uint8 mask (0/255) and optionally erode it.

    Erosion keeps bay boundary paint, shadows along the outline and adjacent
    vehicles from dominating the evidence.
    """
    height, width = int(shape[0]), int(shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    points = polygon_to_int(polygon)
    if len(points) >= 3:
        cv2.fillPoly(mask, [points], 255, lineType=cv2.LINE_8)
    if erode_px > 0 and mask.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
        mask = cv2.erode(mask, kernel)
    return mask


def mask_roi(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return (x, y, w, h) of non-zero pixels, or None if empty."""
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    return cv2.boundingRect(points)


def polygon_iou(first: Polygon, second: Polygon) -> float:
    """Intersection-over-union of two polygons in pixel space (0..1)."""
    if polygon_area(first) < 1 or polygon_area(second) < 1:
        return 0.0
    ax0, ay0, ax1, ay1 = polygon_bbox(first)
    bx0, by0, bx1, by1 = polygon_bbox(second)
    x0 = int(math.floor(min(ax0, bx0)))
    y0 = int(math.floor(min(ay0, by0)))
    x1 = int(math.ceil(max(ax1, bx1)))
    y1 = int(math.ceil(max(ay1, by1)))
    width, height = max(1, x1 - x0), max(1, y1 - y0)
    local_a = [[float(p[0]) - x0, float(p[1]) - y0] for p in first]
    local_b = [[float(p[0]) - x0, float(p[1]) - y0] for p in second]
    mask_a = polygon_mask((height, width), local_a)
    mask_b = polygon_mask((height, width), local_b)
    intersection = int(np.count_nonzero(cv2.bitwise_and(mask_a, mask_b)))
    union = int(np.count_nonzero(cv2.bitwise_or(mask_a, mask_b)))
    return float(intersection) / float(union) if union else 0.0


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """Ray-casting point test; useful for quick hit-testing outside OpenCV."""
    x, y = float(point[0]), float(point[1])
    inside = False
    count = len(polygon)
    for index in range(count):
        x1, y1 = float(polygon[index][0]), float(polygon[index][1])
        x2, y2 = float(polygon[(index + 1) % count][0]), float(polygon[(index + 1) % count][1])
        if (y1 > y) != (y2 > y):
            denominator = (y2 - y1) if (y2 - y1) != 0 else 1e-12
            crossing_x = (x2 - x1) * (y - y1) / denominator + x1
            if x < crossing_x:
                inside = not inside
    return inside


def _bilinear(quad: Polygon, u: float, v: float) -> list[float]:
    """Bilinear interpolation on quad = [top-left, top-right, bottom-right, bottom-left]."""
    if len(quad) != 4:
        raise ValueError("grid generation needs exactly four quad corners")
    top = [
        quad[0][0] + (quad[1][0] - quad[0][0]) * u,
        quad[0][1] + (quad[1][1] - quad[0][1]) * u,
    ]
    bottom = [
        quad[3][0] + (quad[2][0] - quad[3][0]) * u,
        quad[3][1] + (quad[2][1] - quad[3][1]) * u,
    ]
    return [top[0] + (bottom[0] - top[0]) * v, top[1] + (bottom[1] - top[1]) * v]


def grid_polygons(
    quad: Polygon,
    rows: int,
    cols: int,
    gap_fraction: float = 0.06,
) -> list[list[list[float]]]:
    """Assisted ROI definition: subdivide a perspective quad into a bay grid.

    ``quad`` corners are ordered top-left, top-right, bottom-right, bottom-left.
    ``gap_fraction`` is the total gap between neighbouring bays as a fraction of
    the cell size (split evenly on both sides).  The same bilinear logic is
    implemented in the browser editor.
    """
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be >= 1")
    if not 0.0 <= gap_fraction < 0.9:
        raise ValueError("gap_fraction must be in [0, 0.9)")
    half_gap = gap_fraction / 2.0
    polygons: list[list[list[float]]] = []
    for row in range(rows):
        for col in range(cols):
            u0 = (col + half_gap) / cols
            u1 = (col + 1 - half_gap) / cols
            v0 = (row + half_gap) / rows
            v1 = (row + 1 - half_gap) / rows
            polygons.append(
                [
                    _bilinear(quad, u0, v0),
                    _bilinear(quad, u1, v0),
                    _bilinear(quad, u1, v1),
                    _bilinear(quad, u0, v1),
                ]
            )
    return polygons


def iter_enabled_bays(bays: Iterable) -> list:
    return [bay for bay in bays if getattr(bay, "enabled", True)]

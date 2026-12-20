"""Polygon and grid helpers (no camera/model dependencies)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import BAY_A, BAY_OVERLAP

from parksense import geometry
from parksense.config import BayConfig


def test_polygon_area_and_bbox():
    square = [[10, 20], [50, 20], [50, 60], [10, 60]]
    assert geometry.polygon_area(square) == pytest.approx(1600.0)
    # Winding direction must not matter.
    assert geometry.polygon_area(list(reversed(square))) == pytest.approx(1600.0)
    assert geometry.polygon_bbox(square) == (10.0, 20.0, 50.0, 60.0)
    assert geometry.polygon_area([[0, 0], [10, 0]]) == 0.0
    triangle = [[0, 0], [40, 0], [0, 30]]
    assert geometry.polygon_area(triangle) == pytest.approx(600.0)


def test_polygon_mask_rasterises_and_erodes():
    mask = geometry.polygon_mask((180, 320), BAY_A, erode_px=0)
    assert mask.shape == (180, 320)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}
    # 100x100 rectangle drawn with inclusive fill -> 101x101 px.
    assert 10000 <= int(np.count_nonzero(mask)) <= 10205
    eroded = geometry.polygon_mask((180, 320), BAY_A, erode_px=3)
    eroded_area = int(np.count_nonzero(eroded))
    assert 0 < eroded_area < int(np.count_nonzero(mask))
    # Erosion stays inside the original polygon.
    assert not np.any((eroded > 0) & (mask == 0))
    # Pixels outside the polygon are never set.
    assert mask[0, 0] == 0 and mask[179, 319] == 0


def test_polygon_mask_handles_degenerate_input():
    empty = geometry.polygon_mask((50, 50), [[1, 1], [2, 2]])
    assert int(np.count_nonzero(empty)) == 0
    # A polygon outside the image yields an all-zero mask without raising.
    outside = geometry.polygon_mask((50, 50), [[100, 100], [140, 100], [140, 140]])
    assert int(np.count_nonzero(outside)) == 0


def test_mask_roi_bounds():
    mask = geometry.polygon_mask((180, 320), BAY_A)
    x, y, w, h = geometry.mask_roi(mask)
    assert 19 <= x <= 21 and 39 <= y <= 41
    assert 99 <= w <= 101 and 99 <= h <= 101
    assert geometry.mask_roi(np.zeros((10, 10), dtype=np.uint8)) is None


def test_polygon_iou_identical_disjoint_and_partial():
    assert geometry.polygon_iou(BAY_A, BAY_A) == pytest.approx(1.0, abs=1e-6)
    disjoint = [[200, 40], [300, 40], [300, 140], [200, 140]]
    assert geometry.polygon_iou(BAY_A, disjoint) == 0.0
    # BAY_OVERLAP overlaps BAY_A by a 60x100 rectangle; union is 14000 px.
    assert geometry.polygon_iou(BAY_A, BAY_OVERLAP) == pytest.approx(6000 / 14000, abs=0.01)
    assert geometry.polygon_iou(BAY_A, BAY_OVERLAP) == pytest.approx(
        geometry.polygon_iou(BAY_OVERLAP, BAY_A), abs=1e-9
    )
    # Degenerate polygons are simply non-overlapping.
    assert geometry.polygon_iou([[0, 0], [1, 0], [1, 1]], BAY_A) == 0.0


def test_point_in_polygon():
    assert geometry.point_in_polygon((70, 90), BAY_A) is True
    assert geometry.point_in_polygon((150, 90), BAY_A) is False
    assert geometry.point_in_polygon((10, 10), BAY_A) is False
    triangle = [[0, 0], [100, 0], [0, 100]]
    assert geometry.point_in_polygon((10, 10), triangle) is True
    assert geometry.point_in_polygon((90, 90), triangle) is False


def test_grid_polygons_partition_quad_into_rows_and_cols():
    quad = [[100, 50], [500, 50], [540, 250], [60, 250]]
    polygons = geometry.grid_polygons(quad, rows=2, cols=3, gap_fraction=0.1)
    assert len(polygons) == 6
    assert all(len(polygon) == 4 for polygon in polygons)
    # Ordering is row-major.
    first_row_centres = [np.mean([p[0] for p in poly]) for poly in polygons[:3]]
    assert first_row_centres == sorted(first_row_centres)
    # Every corner stays inside the bounding box of the quad.
    xs = [p[0] for poly in polygons for p in poly]
    ys = [p[1] for poly in polygons for p in poly]
    assert min(xs) >= 60 - 1e-6 and max(xs) <= 540 + 1e-6
    assert min(ys) >= 50 - 1e-6 and max(ys) <= 250 + 1e-6
    # Gaps produce strictly disjoint bays.
    for i, first in enumerate(polygons):
        for second in polygons[i + 1 :]:
            assert geometry.polygon_iou(first, second) == 0.0
    # Total area is below the quad area because of the gaps.
    quad_area = geometry.polygon_area(quad)
    total = sum(geometry.polygon_area(poly) for poly in polygons)
    assert 0.75 * quad_area < total < 0.85 * quad_area


def test_grid_polygons_without_gap_tiles_the_quad():
    quad = [[0, 0], [200, 0], [200, 100], [0, 100]]
    polygons = geometry.grid_polygons(quad, 2, 2, gap_fraction=0.0)
    assert all(geometry.polygon_area(poly) == pytest.approx(5000.0) for poly in polygons)
    assert sum(geometry.polygon_area(poly) for poly in polygons) == pytest.approx(20000.0)


def test_grid_polygons_validation():
    quad = [[0, 0], [10, 0], [10, 10], [0, 10]]
    with pytest.raises(ValueError):
        geometry.grid_polygons(quad, 0, 2)
    with pytest.raises(ValueError):
        geometry.grid_polygons(quad, 2, 0)
    with pytest.raises(ValueError):
        geometry.grid_polygons(quad, 1, 1, gap_fraction=0.95)
    with pytest.raises(ValueError):
        geometry.grid_polygons([[0, 0], [10, 0], [10, 10]], 1, 1)


def test_iter_enabled_bays_skips_disabled():
    enabled = BayConfig(id="A", polygon=BAY_A)
    disabled = BayConfig(id="B", polygon=BAY_OVERLAP, enabled=False)
    result = geometry.iter_enabled_bays([enabled, disabled])
    assert [bay.id for bay in result] == ["A"]

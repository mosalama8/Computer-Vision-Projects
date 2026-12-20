"""Sheet geometry: where every marker and bubble is, in millimetres and pixels."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from .config import LayoutConfig
from .models import ConfigError

Point = Tuple[float, float]


def n_blocks(L: LayoutConfig) -> int:
    return math.ceil(L.n_questions / L.rows_per_block)


def block_pitch(L: LayoutConfig) -> float:
    if L.block_pitch_mm:
        return L.block_pitch_mm
    return (L.page_w_mm - L.questions_left_mm - L.right_margin_mm) / n_blocks(L)


def question_positions(L: LayoutConfig) -> Dict[Tuple[int, int], Point]:
    """{(question 1-based, option index 0-based): (x_mm, y_mm)} of each bubble centre."""
    pitch = block_pitch(L)
    out: Dict[Tuple[int, int], Point] = {}
    for q in range(1, L.n_questions + 1):
        b, r = divmod(q - 1, L.rows_per_block)
        for k in range(L.n_options):
            out[(q, k)] = (L.questions_left_mm + b * pitch + k * L.option_pitch_mm,
                           L.questions_top_mm + r * L.row_pitch_mm)
    return out


def id_positions(L: LayoutConfig) -> Dict[Tuple[int, int], Point]:
    """{(column 0-based, digit 0-9): (x_mm, y_mm)}."""
    return {(c, d): (L.id_left_mm + c * L.id_col_pitch_mm, L.id_top_mm + d * L.id_row_pitch_mm)
            for c in range(L.id_digits) for d in range(10)}


def marker_centres_mm(L: LayoutConfig) -> List[Point]:
    """TL (big), TR, BR, BL marker centres."""
    i = L.marker_inset_mm
    return [(i, i), (L.page_w_mm - i, i), (L.page_w_mm - i, L.page_h_mm - i), (i, L.page_h_mm - i)]


def marker_sizes_mm(L: LayoutConfig) -> List[float]:
    return [L.marker_big_mm, L.marker_mm, L.marker_mm, L.marker_mm]


def mm_to_px(mm: float, dpi: float) -> float:
    return mm * dpi / 25.4


def canonical_size(L: LayoutConfig, dpi: int) -> Tuple[int, int]:
    """(width_px, height_px) of the rectified page."""
    return int(round(mm_to_px(L.page_w_mm, dpi))), int(round(mm_to_px(L.page_h_mm, dpi)))


def positions_px(positions: Dict, dpi: float) -> Dict:
    return {k: (mm_to_px(x, dpi), mm_to_px(y, dpi)) for k, (x, y) in positions.items()}


def validate_layout(L: LayoutConfig) -> None:
    """Reject layouts that cannot physically fit or would make bubbles collide."""
    d = L.bubble_diameter_mm
    if d <= 1.5:
        raise ConfigError("layout.bubble_diameter_mm is too small to mark reliably (> 1.5 mm).")
    if L.option_pitch_mm < d * 1.5 or L.row_pitch_mm < d * 1.4:
        raise ConfigError(
            "Bubbles would be too close: need option_pitch_mm >= 1.5 x diameter and "
            "row_pitch_mm >= 1.4 x diameter.")
    pitch = block_pitch(L)
    block_w = (L.n_options - 1) * L.option_pitch_mm + d
    if block_w + 12 > pitch:
        raise ConfigError(
            f"Not enough width for {n_blocks(L)} question block(s): each needs "
            f"~{block_w + 12:.0f} mm but only {pitch:.0f} mm is available. Use fewer questions per "
            "page, more rows_per_block, fewer options, or a smaller option_pitch_mm.")
    last_y = L.questions_top_mm + (min(L.rows_per_block, L.n_questions) - 1) * L.row_pitch_mm
    limit = L.page_h_mm - L.marker_inset_mm - L.marker_big_mm / 2 - 2
    if last_y + d / 2 > limit:
        raise ConfigError(
            f"Questions run off the page bottom (last row at {last_y:.0f} mm, limit {limit:.0f} mm). "
            "Reduce rows_per_block or row_pitch_mm.")
    if L.id_digits:
        id_right = L.id_left_mm + (L.id_digits - 1) * L.id_col_pitch_mm + d / 2
        if id_right > L.page_w_mm - L.right_margin_mm:
            raise ConfigError("The student-ID grid is wider than the page; reduce id_digits or id_col_pitch_mm.")
        id_bottom = L.id_top_mm + 9 * L.id_row_pitch_mm + d / 2
        if id_bottom > L.questions_top_mm - 9:
            raise ConfigError("The student-ID grid overlaps the question area; move questions_top_mm "
                              "down or id_top_mm up.")
        if L.id_row_pitch_mm < d * 1.4 or L.id_col_pitch_mm < d * 1.5:
            raise ConfigError("ID bubbles are too close together.")


def expected_aspect(L: LayoutConfig) -> float:
    """Width/height of the marker rectangle (TL-TR distance over TL-BL distance)."""
    return (L.page_w_mm - 2 * L.marker_inset_mm) / (L.page_h_mm - 2 * L.marker_inset_mm)


def array_px(points: List[Point], dpi: float) -> np.ndarray:
    return np.array([(mm_to_px(x, dpi), mm_to_px(y, dpi)) for x, y in points], dtype=np.float32)

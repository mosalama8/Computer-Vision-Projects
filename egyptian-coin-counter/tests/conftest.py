"""Shared test helpers.

All denominations/diameters here are ARBITRARY PLACEHOLDERS for synthetic images.
They say nothing about real Egyptian coins.
"""
import pytest

from coincounter.config import Config

PX_PER_MM = 6.0
CARD_MM = (85.60, 53.98)


def make_config(**overrides) -> Config:
    data = {
        "currency": {"code": "TST", "symbol": "TST"},
        "hough": {"min_radius_frac": 0.03, "max_radius_frac": 0.10},
        "reference": {"mode": "rectangle",
                      "rectangle": {"width_mm": CARD_MM[0], "height_mm": CARD_MM[1]}},
        "denominations": [
            {"id": "a", "label": "A", "value": 0.5, "diameter_mm": 20.8, "tolerance_mm": 1.0},
            {"id": "b", "label": "B", "value": 1.0, "diameter_mm": 25.8, "tolerance_mm": 1.0},
            {"id": "c", "label": "C", "value": 5.0, "diameter_mm": 30.8, "tolerance_mm": 1.0},
        ],
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(data.get(k), dict):
            data[k].update(v)
        else:
            data[k] = v
    return Config.from_dict(data)


@pytest.fixture
def cfg() -> Config:
    return make_config()

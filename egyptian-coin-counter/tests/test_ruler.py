"""Ruler-calibration tests on synthetic images (a drawn ruler with 1 mm ticks)."""
import pytest

from coincounter.models import CalibrationError
from coincounter.pipeline import CoinPipeline
from coincounter.synthetic import make_scene

from conftest import PX_PER_MM, make_config

COINS = [(250, 300, 20.0), (480, 330, 25.0), (250, 620, 25.0), (500, 640, 30.0)]


def cfg(tick_mm=None, **kw):
    ruler = {"tick_mm": tick_mm} if tick_mm else {}
    return make_config(reference={"mode": "ruler", "ruler": ruler}, **kw)


def scene(angle=0.0, ruler=True, ppm=PX_PER_MM, size=(1200, 1600)):
    r = (1350, 600, 150.0, 20.0, angle) if ruler else None
    return make_scene(COINS, px_per_mm=ppm, size_hw=size, ruler=r, seed=5)


@pytest.mark.parametrize("angle", [0.0, 90.0, 20.0, -35.0, 160.0])
def test_ruler_scale_recovered_at_any_orientation(angle):
    res = CoinPipeline(cfg()).process(scene(angle))
    assert res.calibration.ok and res.calibration.mode == "ruler"
    assert res.calibration.px_per_mm == pytest.approx(PX_PER_MM, rel=0.02)
    assert res.summary["detected_coins"] == len(COINS)


@pytest.mark.parametrize("ppm", [4.0, 9.0])
def test_ruler_scale_at_other_magnifications(ppm):
    res = CoinPipeline(cfg()).process(scene(10.0, ppm=ppm))
    assert res.calibration.px_per_mm == pytest.approx(ppm, rel=0.02)


def test_ruler_polygon_is_excluded_from_coins():
    res = CoinPipeline(cfg()).process(scene(15.0))
    assert res.calibration.reference_polygon and res.summary["detected_coins"] == len(COINS)


def test_missing_ruler_is_a_clear_error_not_a_crash():
    res = CoinPipeline(cfg()).process(scene(ruler=False))
    msg = next(i.message for i in res.issues if i.code == "calibration_failed")
    assert "No ruler found" in msg and res.status == "partial"


def test_tick_spacing_in_config_scales_the_result():
    # If the finest ticks were 2 mm apart, the same picture means twice the px/mm.
    res = CoinPipeline(cfg(tick_mm=2.0)).process(scene(0.0))
    assert res.calibration.px_per_mm == pytest.approx(PX_PER_MM / 2, rel=0.03)


def test_bad_ruler_config_rejected():
    from coincounter.config import Config
    from coincounter.models import ConfigError
    with pytest.raises(ConfigError):
        Config.from_dict({"reference": {"mode": "ruler", "ruler": {"tick_mm": -1}}})

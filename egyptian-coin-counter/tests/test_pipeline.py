"""Pipeline tests on SYNTHETIC images.

These verify the geometry/logic of the code.  They are NOT an accuracy
evaluation on real coin photos and must not be quoted as one.
"""
import cv2
import numpy as np
import pytest

from coincounter.annotate import annotate
from coincounter.calibration import calibrate
from coincounter.imageio import load_image, validate_image
from coincounter.models import CalibrationError, ImageLoadError
from coincounter.pipeline import CoinPipeline
from coincounter.preprocess import prepare
from coincounter.synthetic import make_scene

from conftest import CARD_MM, PX_PER_MM, make_config

GOOD_COINS = [(300, 300, 20.0), (520, 330, 25.0), (760, 300, 30.0),
              (350, 620, 25.0), (600, 640, 20.0), (880, 600, 30.0)]
CARD = (1250, 300, CARD_MM[0], CARD_MM[1], 8.0)


def scene(coins=GOOD_COINS, card=CARD, **kw):
    return make_scene(coins, px_per_mm=PX_PER_MM, card=card, seed=3, **kw)


def codes(result):
    return {i.code for i in result.issues}


def test_happy_path_counts_and_total(cfg):
    res = CoinPipeline(cfg).process(scene())
    assert res.status == "ok"
    assert res.summary["detected_coins"] == 6
    by_id = {r["id"]: r["count"] for r in res.summary["per_denomination"]}
    assert by_id == {"a": 2, "b": 2, "c": 2}
    assert res.summary["grand_total"] == pytest.approx(2 * 0.5 + 2 * 1.0 + 2 * 5.0)
    assert res.summary["total_is_complete"]
    assert res.calibration.px_per_mm == pytest.approx(PX_PER_MM, rel=0.02)


@pytest.mark.parametrize("angle", [0.0, 25.0, 90.0, 140.0])
def test_card_orientation_does_not_matter(cfg, angle):
    img = scene(card=(1250, 300, CARD_MM[0], CARD_MM[1], angle))
    res = CoinPipeline(cfg).process(img)
    assert res.calibration.ok
    assert res.calibration.px_per_mm == pytest.approx(PX_PER_MM, rel=0.02)


def test_reference_card_is_not_counted_as_a_coin(cfg):
    res = CoinPipeline(cfg).process(scene())
    assert res.summary["detected_coins"] == len(GOOD_COINS)


def test_resolution_independence(cfg):
    """The same scene at 2x resolution should give the same answer."""
    big = make_scene([(x * 2, y * 2, d) for x, y, d in GOOD_COINS], px_per_mm=2 * PX_PER_MM,
                     size_hw=(2400, 3200), card=(2500, 600, CARD_MM[0], CARD_MM[1], 8.0), seed=3)
    res = CoinPipeline(cfg).process(big)
    assert res.summary["grand_total"] == pytest.approx(2 * 0.5 + 2 * 1.0 + 2 * 5.0)


def test_missing_reference_gives_error_and_uncalibrated_coins(cfg):
    res = CoinPipeline(cfg).process(scene(card=None))
    assert "calibration_failed" in codes(res)
    assert res.status == "partial"
    assert all(c.status == "uncalibrated" and c.diameter_mm is None for c in res.coins)
    assert res.summary["grand_total"] == 0.0 and not res.summary["total_is_complete"]


def test_unconfigured_reference_dimensions_explains_what_to_do():
    cfg = make_config(reference={"rectangle": {"width_mm": None, "height_mm": None}})
    res = CoinPipeline(cfg).process(scene())
    msg = next(i.message for i in res.issues if i.code == "calibration_failed")
    assert "width_mm" in msg


def test_two_matching_rectangles_is_ambiguous(cfg):
    img = make_scene(GOOD_COINS, px_per_mm=PX_PER_MM, seed=3, card=CARD)
    box = cv2.boxPoints(((1250, 800), (CARD_MM[0] * PX_PER_MM, CARD_MM[1] * PX_PER_MM), 8.0))
    cv2.fillPoly(img, [box.astype(np.int32)], (245, 245, 240), cv2.LINE_AA)
    res = CoinPipeline(cfg).process(img)
    msg = next(i.message for i in res.issues if i.code == "calibration_failed")
    assert "rectangles match" in msg


def test_wrong_size_rectangle_is_rejected(cfg):
    res = CoinPipeline(cfg).process(scene(card=(1250, 300, 60.0, 60.0, 0.0)))
    assert "calibration_failed" in codes(res)


def test_overlapping_coins_are_flagged(cfg):
    coins = [(300, 300, 25.0), (410, 300, 25.0)]   # centres 110px apart, radii 75 -> overlap
    res = CoinPipeline(cfg).process(scene(coins=coins + GOOD_COINS[3:]))
    flagged = [c for c in res.coins if "possible_overlap" in c.flags]
    assert flagged and "overlap" in codes(res)
    assert all(c.confidence <= 0.5 for c in flagged)


def test_coin_outside_every_tolerance_is_unclassified_and_excluded(cfg):
    res = CoinPipeline(cfg).process(scene(coins=GOOD_COINS + [(1000, 900, 36.0)]))
    odd = [c for c in res.coins if c.status == "unclassified"]
    assert len(odd) == 1 and 35 < odd[0].diameter_mm < 38
    assert not res.summary["total_is_complete"]
    assert "unclassified" in codes(res)
    assert res.summary["grand_total"] == pytest.approx(2 * 0.5 + 2 * 1.0 + 2 * 5.0)


def test_coin_between_denominations_is_ambiguous():
    # Wide tolerances so a mid-size coin is "plausibly either"; it must be flagged,
    # not silently assigned with high confidence.
    cfg = make_config(denominations=[
        {"id": "a", "label": "A", "value": 0.5, "diameter_mm": 20.8, "tolerance_mm": 3.0},
        {"id": "b", "label": "B", "value": 1.0, "diameter_mm": 25.8, "tolerance_mm": 3.0},
    ])
    res = CoinPipeline(cfg).process(scene(coins=[(300, 300, 22.5), (600, 300, 25.0)]))
    amb = [c for c in res.coins if c.status == "ambiguous"]
    assert len(amb) == 1 and amb[0].confidence < 0.5
    assert "ambiguous" in codes(res) and not res.summary["total_is_complete"]


def test_coin_outside_tolerance_between_denominations_is_unclassified(cfg):
    res = CoinPipeline(cfg).process(scene(coins=[(300, 300, 22.8), (600, 300, 25.0)]))
    assert [c.status for c in res.coins].count("unclassified") == 1


def test_no_denominations_configured_measures_only():
    cfg = make_config(denominations=[])
    res = CoinPipeline(cfg).process(scene())
    assert "no_denominations" in codes(res)
    assert all(c.diameter_mm for c in res.coins)
    assert res.summary["grand_total"] == 0.0


def test_no_circles_found_is_a_clear_failure(cfg):
    res = CoinPipeline(cfg).process(scene(coins=[]))
    assert res.status == "failed" and "no_circles" in codes(res)


def test_blank_image_rejected(cfg):
    with pytest.raises(ImageLoadError, match="uniform"):
        CoinPipeline(cfg).process(np.full((800, 800, 3), 128, np.uint8))


def test_tiny_image_rejected(cfg):
    with pytest.raises(ImageLoadError, match="too small"):
        CoinPipeline(cfg).process(np.zeros((100, 100, 3), np.uint8))


def test_undecodable_bytes_and_missing_file():
    with pytest.raises(ImageLoadError, match="decode"):
        load_image(b"definitely not an image")
    with pytest.raises(ImageLoadError, match="empty"):
        load_image(b"")
    with pytest.raises(ImageLoadError, match="not found"):
        load_image("nope.jpg")


def test_load_image_roundtrip(tmp_path):
    p = tmp_path / "x.png"
    cv2.imwrite(str(p), scene())
    assert load_image(p).shape == (1200, 1600, 3)
    ok, buf = cv2.imencode(".jpg", scene())
    assert load_image(buf.tobytes()).shape == (1200, 1600, 3)


def test_circle_reference_mode():
    cfg = make_config(reference={"mode": "circle", "circle": {"diameter_mm": 40.0, "selector": "largest"}})
    img = make_scene(GOOD_COINS, px_per_mm=PX_PER_MM, seed=3, ref_circle=(1200, 900, 40.0))
    res = CoinPipeline(cfg).process(img)
    assert res.calibration.mode == "circle"
    assert res.calibration.px_per_mm == pytest.approx(PX_PER_MM, rel=0.03)
    assert res.summary["detected_coins"] == len(GOOD_COINS)


def test_manual_mode_and_missing_value():
    cfg = make_config(reference={"mode": "manual", "manual_px_per_mm": PX_PER_MM})
    res = CoinPipeline(cfg).process(scene(card=None))
    assert res.calibration.mode == "manual" and res.summary["detected_coins"] == 6
    bad = make_config(reference={"mode": "manual"})
    gray = prepare(scene(), bad.preprocess).gray_full
    with pytest.raises(CalibrationError):
        calibrate(gray, [], bad.reference)


def test_refine_toggle_both_work():
    for flag in (True, False):
        cfg = make_config(hough={"refine_radius": flag})
        res = CoinPipeline(cfg).process(scene())
        assert res.summary["detected_coins"] == 6


def test_annotation_and_json_export(cfg):
    img = scene()
    res = CoinPipeline(cfg).process(img)
    out = annotate(img, res)
    assert out.shape == img.shape and not np.array_equal(out, img)
    import json
    json.dumps(res.to_dict())  # must be serialisable


def test_blur_warning_is_soft(cfg):
    blurry = cv2.GaussianBlur(scene(), (0, 0), 25)
    issues = validate_image(blurry, cfg.quality)   # may raise if flat; otherwise warns
    assert any(i.code == "possibly_blurry" for i in issues)

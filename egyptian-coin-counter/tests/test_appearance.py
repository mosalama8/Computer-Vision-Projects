"""Tests for false-circle rejection, bimetallic outer-ring completion and the appearance check.

Synthetic images only; the real-photo evidence for these thresholds is described in the README.
"""
import cv2
import numpy as np
import pytest

from coincounter.appearance import measure_appearance
from coincounter.classify import classify_diameter
from coincounter.config import ClassifyConfig, Denomination
from coincounter.detect import drop_concentric, edge_support
from coincounter.models import Circle
from coincounter.pipeline import CoinPipeline
from coincounter.synthetic import make_scene

from conftest import CARD_MM, PX_PER_MM, make_config

CARD = (1250, 300, CARD_MM[0], CARD_MM[1], 8.0)
KINDS = ["gold", "silver", "bimetal", "holed", "gold", "bimetal"]
COINS = [(300, 300, 24.0), (560, 320, 21.0), (800, 300, 26.0),
         (350, 620, 26.0), (620, 640, 24.0), (880, 620, 26.0)]


def dens():
    return [
        {"id": "g", "label": "G", "value": 0.5, "diameter_mm": 24.8, "tolerance_mm": 1.5, "appearance": "gold"},
        {"id": "s", "label": "S", "value": 0.25, "diameter_mm": 21.8, "tolerance_mm": 1.5, "appearance": "silver"},
        {"id": "b", "label": "B", "value": 1.0, "diameter_mm": 26.8, "tolerance_mm": 1.5, "appearance": "bimetal"},
        {"id": "h", "label": "H", "value": 0.1, "appearance": "holed"},   # no diameter yet
    ]


def appearance_cfg(**classify):
    return make_config(denominations=dens(), classify={"use_appearance": True, **classify})


def test_edge_support_distinguishes_coin_from_texture():
    img = make_scene([(400, 400, 25.0)], px_per_mm=PX_PER_MM, size_hw=(800, 800))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r = 25.0 * PX_PER_MM / 2
    assert edge_support(gray, Circle(400, 400, r), 5.0) > 0.95
    assert edge_support(gray, Circle(150, 150, r), 5.0) < 0.2            # empty paper
    assert edge_support(gray, Circle(10, 10, r), 5.0) == 0.0             # mostly off-frame


def test_bimetal_coin_measures_outer_rim_not_inner_disc():
    cfg = make_config()
    img = make_scene([(400, 400, 26.0), (800, 400, 26.0)], px_per_mm=PX_PER_MM, card=CARD,
                     kinds=["bimetal", "bimetal"], seed=2)
    res = CoinPipeline(cfg).process(img)
    d = sorted(c.diameter_mm for c in res.coins)
    # Drawn outer diameter is 26 mm (~26.8 measured on plain synthetic coins); the inner gold
    # disc is ~17.7 mm.  The synthetic outline is a 3 px dark band that the edge fit lands
    # on the inner side of, so allow ~2 mm of slack - the point is "outer rim, not inner disc".
    assert len(d) == 2 and all(23.0 < x < 28.5 for x in d), d
    assert any(i.code == "outer_ring_used" for i in res.issues)


def test_ring_completion_can_be_disabled():
    cfg = make_config(hough={"complete_outer_ring": False, "refine_radius": False})
    img = make_scene([(400, 400, 26.0)], px_per_mm=PX_PER_MM, card=CARD, kinds=["bimetal"], seed=2)
    res = CoinPipeline(cfg).process(img)
    assert not any(i.code == "outer_ring_used" for i in res.issues)


def test_weak_circle_is_dropped_and_reported():
    img = make_scene([(300, 300, 25.0), (600, 300, 25.0)], px_per_mm=PX_PER_MM, card=CARD, seed=2)
    # faint 40% arc that Hough may fit, but which is not a closed coin outline
    cv2.ellipse(img, (900, 700), (75, 75), 0, 0, 140, (150, 150, 150), 2, cv2.LINE_AA)
    on = CoinPipeline(make_config()).process(img)
    assert on.summary["detected_coins"] == 2
    off = CoinPipeline(make_config(hough={"min_edge_support": 0.0})).process(img)
    assert off.summary["detected_coins"] >= on.summary["detected_coins"]


def test_drop_concentric_keeps_largest():
    out = drop_concentric([Circle(100, 100, 40), Circle(102, 99, 28), Circle(300, 300, 40)])
    assert sorted(round(c.r) for c in out) == [40, 40]


def test_appearance_kinds_recovered_on_synthetic_scene():
    cfg = appearance_cfg()
    img = make_scene(COINS, px_per_mm=PX_PER_MM, card=CARD, kinds=KINDS, seed=4)
    res = CoinPipeline(cfg).process(img)
    by_pos = {(round(c.x / 50), round(c.y / 50)): c.appearance for c in res.coins}
    want = {(round(x / 50), round(y / 50)): k for (x, y, _), k in zip(COINS, KINDS)}
    assert by_pos == want


def test_appearance_pipeline_classifies_and_flags_appearance_only_coins():
    cfg = appearance_cfg()
    img = make_scene(COINS, px_per_mm=PX_PER_MM, card=CARD, kinds=KINDS, seed=4)
    res = CoinPipeline(cfg).process(img)
    status = {c.denomination_id: c.status for c in res.coins}
    assert status["h"] == "classified_by_appearance"                  # no diameter configured
    assert all(c.status == "classified" for c in res.coins if c.denomination_id in ("g", "s", "b"))
    assert any(i.code == "appearance_only" for i in res.issues)
    assert any(i.code == "appearance_unvalidated" for i in res.issues)
    assert res.summary["grand_total"] == pytest.approx(2 * 0.5 + 0.25 + 2 * 1.0 + 0.1)


def test_appearance_off_by_default_leaves_no_appearance_data():
    res = CoinPipeline(make_config(denominations=dens())).process(
        make_scene(COINS, px_per_mm=PX_PER_MM, card=CARD, kinds=KINDS, seed=4))
    assert all(c.appearance is None for c in res.coins)


def test_scene_without_gold_reference_does_not_crash():
    cfg = appearance_cfg()
    img = make_scene([(300, 300, 21.0), (600, 300, 21.0)], px_per_mm=PX_PER_MM, card=CARD,
                     kinds=["silver", "silver"], seed=4)
    res = CoinPipeline(cfg).process(img)
    assert {c.appearance for c in res.coins} == {"silver"}


# ---- classify_diameter unit tests --------------------------------------------------------
def D(i, v, d, a, tol=1.0):
    return Denomination(id=i, label=i.upper(), value=v, diameter_mm=d, tolerance_mm=tol, appearance=a)


def test_appearance_restricts_candidates_even_if_size_fits_another():
    ds = [D("a", 1, 25.0, "bimetal"), D("b", 0.5, 25.2, "gold")]
    cfg = ClassifyConfig(use_appearance=True)
    assert classify_diameter(25.1, ds, cfg, appearance="gold").denomination.id == "b"
    assert classify_diameter(25.1, ds, cfg, appearance="bimetal").denomination.id == "a"
    # without the appearance check the two are ambiguous by size alone
    assert classify_diameter(25.1, ds, ClassifyConfig()).status == "ambiguous"


def test_size_mismatch_for_appearance_is_unclassified_with_reason():
    r = classify_diameter(31.0, [D("a", 1, 25.0, "gold")], ClassifyConfig(use_appearance=True),
                          appearance="gold")
    assert r.status == "unclassified" and "size_mismatch_for_appearance" in r.flags


def test_appearance_with_no_matching_denomination():
    r = classify_diameter(25.0, [D("a", 1, 25.0, "gold")], ClassifyConfig(use_appearance=True),
                          appearance="silver")
    assert r.status == "unclassified" and "appearance_matches_no_denomination" in r.flags


def test_appearance_ignored_when_no_denomination_declares_one():
    ds = [D("a", 1, 25.0, None)]
    r = classify_diameter(25.0, ds, ClassifyConfig(use_appearance=True), appearance="gold")
    assert r.status == "classified"

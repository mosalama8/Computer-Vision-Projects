import numpy as np

from coincounter.classify import classify_diameter, color_distance, mean_hsv
from coincounter.config import ClassifyConfig, Denomination
from coincounter.models import Circle


def dens(*specs):
    return [Denomination(id=i, label=i.upper(), value=v, diameter_mm=d, tolerance_mm=t,
                         color_hsv=c) for i, v, d, t, c in specs]


CFG = ClassifyConfig()


def test_exact_match_full_confidence():
    r = classify_diameter(25.0, dens(("a", 1, 20, 1, None), ("b", 2, 25, 1, None)), CFG)
    assert r.status == "classified" and r.denomination.id == "b"
    assert r.confidence == 1.0


def test_confidence_decreases_with_distance():
    d = dens(("a", 1, 20, 1, None), ("b", 2, 30, 1, None))
    near = classify_diameter(20.1, d, CFG).confidence
    far = classify_diameter(20.8, d, CFG).confidence
    assert near > far > 0


def test_outside_tolerance_is_unclassified():
    r = classify_diameter(27.0, dens(("a", 1, 20, 1, None), ("b", 2, 30, 1, None)), CFG)
    assert r.status == "unclassified" and r.denomination is None
    assert "outside_all_tolerances" in r.flags


def test_ambiguous_between_close_denominations():
    d = dens(("a", 1, 24.0, 1, None), ("b", 2, 24.6, 1, None))
    r = classify_diameter(24.3, d, CFG)
    assert r.status == "ambiguous"
    assert r.confidence < 0.7


def test_no_diameters_configured():
    r = classify_diameter(25.0, dens(("a", 1, None, None, None)), CFG)
    assert r.status == "unclassified"
    assert "no_denomination_diameters_configured" in r.flags


def test_disabled_denomination_ignored():
    d = dens(("a", 1, 25, 1, None))
    d[0].enabled = False
    assert classify_diameter(25, d, CFG).denomination is None


def test_color_tiebreak_only_when_enabled_and_profiles_exist():
    d = dens(("a", 1, 24.0, 1, [20, 200, 200]), ("b", 2, 24.4, 1, [5, 60, 150]))
    off = classify_diameter(24.2, d, CFG, color_hsv=[20, 200, 200])
    assert off.status == "ambiguous"
    on = classify_diameter(24.2, d, ClassifyConfig(use_color=True), color_hsv=[20, 200, 200])
    assert on.status == "classified_by_color" and on.denomination.id == "a"
    assert on.confidence <= ClassifyConfig().color_confidence_cap
    # no profile for one candidate -> colour cannot decide
    d[1].color_hsv = None
    again = classify_diameter(24.2, d, ClassifyConfig(use_color=True), color_hsv=[20, 200, 200])
    assert again.status == "ambiguous"


def test_color_distance_hue_wraps():
    assert color_distance([2, 100, 100], [178, 100, 100]) < color_distance([2, 100, 100], [90, 100, 100])


def test_mean_hsv_reads_annulus():
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = (0, 200, 0)  # green BGR
    h, s, v = mean_hsv(img, Circle(100, 100, 50))
    assert 55 <= h <= 65 and s > 200
    assert mean_hsv(img, Circle(-100, -100, 5)) is None

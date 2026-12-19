"""Tests for the calibration and validation scripts (synthetic data only)."""
import importlib.util
from pathlib import Path

import cv2
import pytest
import yaml

from coincounter.config import Config
from coincounter.synthetic import make_scene

from conftest import CARD_MM, PX_PER_MM

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def blank_cfg(**extra):
    data = {
        "hough": {"min_radius_frac": 0.03, "max_radius_frac": 0.10},
        "reference": {"mode": "rectangle",
                      "rectangle": {"width_mm": CARD_MM[0], "height_mm": CARD_MM[1]}},
        "denominations": [  # diameters unknown on purpose: the script must measure them
            {"id": "a", "label": "A", "value": 0.5},
            {"id": "b", "label": "B", "value": 1.0},
        ],
    }
    data.update(extra)
    return Config.from_dict(data)


def write_scene(path, dmm, seed):
    coins = [(250 + 250 * i, 300 + 250 * j, dmm) for i in range(3) for j in range(2)]
    img = make_scene(coins, px_per_mm=PX_PER_MM, card=(1250, 300, *CARD_MM, 5.0), seed=seed)
    cv2.imwrite(str(path), img)


@pytest.fixture
def reference_dir(tmp_path):
    for did, dmm in (("a", 20.0), ("b", 25.0)):
        d = tmp_path / "ref" / did
        d.mkdir(parents=True)
        for k in range(2):
            write_scene(d / f"{k}.png", dmm, seed=k)
    (tmp_path / "ref" / "unknown_folder").mkdir()
    return tmp_path / "ref"


def test_calibrate_denominations_measures_and_writes(reference_dir, tmp_path):
    cal = load_script("calibrate_denominations")
    cfg = blank_cfg()
    stats = cal.measure_folder(cfg, reference_dir)
    assert set(stats) == {"a", "b"}                    # unknown folder skipped
    assert stats["a"]["n"] == 12 and stats["b"]["n"] == 12
    assert stats["a"]["median"] == pytest.approx(20.8, abs=0.5)   # drawn 20 + rim/edge bias
    assert stats["b"]["median"] == pytest.approx(25.8, abs=0.5)
    assert stats["b"]["median"] - stats["a"]["median"] == pytest.approx(5.0, abs=0.3)

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.to_dict()))
    out = tmp_path / "measured.yaml"
    assert cal.main(["--config", str(cfg_path), "--dir", str(reference_dir),
                     "--write", str(out)]) == 0
    written = yaml.safe_load(out.read_text())["denominations"]
    assert all(d["diameter_mm"] > 0 and d["tolerance_mm"] >= 0.3 for d in written)
    Config.from_dict({"denominations": written})       # must round-trip through the loader


def test_calibrate_warns_when_windows_overlap():
    cal = load_script("calibrate_denominations")
    cfg = blank_cfg()
    dens = [{"id": "a", "diameter_mm": 24.0, "tolerance_mm": 0.8},
            {"id": "b", "diameter_mm": 24.9, "tolerance_mm": 0.8}]
    assert cal.overlap_warnings(cfg, dens)


def test_calibrate_requires_denominations_in_config(tmp_path):
    cal = load_script("calibrate_denominations")
    from coincounter.models import CoinCounterError
    with pytest.raises(CoinCounterError, match="no denominations"):
        cal.measure_folder(Config.from_dict({}), tmp_path)


def test_validate_script_reports_matches_and_mismatches(tmp_path):
    val = load_script("validate")
    coins = [(300, 300, 20.0), (550, 300, 25.0), (800, 300, 30.0)]
    cv2.imwrite(str(tmp_path / "ok.png"),
                make_scene(coins, px_per_mm=PX_PER_MM, card=(1250, 300, *CARD_MM, 5.0), seed=1))
    cv2.imwrite(str(tmp_path / "nocard.png"), make_scene(coins, px_per_mm=PX_PER_MM, seed=2))
    (tmp_path / "truth.csv").write_text(
        "filename,expected_total,count_a,count_b,count_c\n"
        "ok.png,6.5,1,1,1\n"
        "nocard.png,6.5,1,1,1\n"
        "missing.png,1,,,\n")
    cfg = Config.from_dict({
        "hough": {"min_radius_frac": 0.03, "max_radius_frac": 0.10},
        "reference": {"rectangle": {"width_mm": CARD_MM[0], "height_mm": CARD_MM[1]}},
        "denominations": [
            {"id": "a", "label": "A", "value": 0.5, "diameter_mm": 20.8, "tolerance_mm": 1.0},
            {"id": "b", "label": "B", "value": 1.0, "diameter_mm": 25.8, "tolerance_mm": 1.0},
            {"id": "c", "label": "C", "value": 5.0, "diameter_mm": 30.8, "tolerance_mm": 1.0}]})
    report = val.evaluate(cfg, tmp_path, tmp_path / "truth.csv")
    rows = {r["filename"]: r for r in report["rows"]}
    assert rows["ok.png"]["total_error"] == pytest.approx(0.0)
    assert not rows["ok.png"]["count_mismatches"]
    assert rows["missing.png"]["status"] == "load_error"
    assert rows["nocard.png"]["detected_total"] == 0.0      # uncalibrated -> nothing counted
    agg = report["aggregate"]
    assert agg["images_in_truth_file"] == 3 and agg["exact_total_matches"] == 1

import pytest

from coincounter.config import Config, apply_overrides, load_config, load_config_dict
from coincounter.models import ConfigError


def test_default_yaml_loads():
    cfg = load_config("config/default.yaml")
    assert cfg.denominations == []          # intentionally empty: no invented specs
    assert cfg.reference.rectangle.width_mm is None


def test_demo_yaml_loads():
    cfg = load_config("config/demo.yaml")
    assert len(cfg.denominations) == 3


def test_unknown_key_rejected():
    with pytest.raises(ConfigError, match="Unknown key"):
        Config.from_dict({"hough": {"param_2": 10}})
    with pytest.raises(ConfigError, match="Unknown top-level"):
        Config.from_dict({"houghh": {}})


def test_even_blur_kernel_rejected():
    with pytest.raises(ConfigError, match="odd"):
        Config.from_dict({"preprocess": {"blur_kernel": 8}})


def test_bad_radius_fracs_rejected():
    with pytest.raises(ConfigError):
        Config.from_dict({"hough": {"min_radius_frac": 0.2, "max_radius_frac": 0.1}})


def test_duplicate_denomination_ids_rejected():
    d = {"id": "x", "label": "X", "value": 1}
    with pytest.raises(ConfigError, match="Duplicate"):
        Config.from_dict({"denominations": [d, d]})


def test_overrides_parse_types():
    data = apply_overrides({}, ["hough.param2=22.5", "classify.use_color=true",
                                "reference.circle.selector=smallest"])
    assert data["hough"]["param2"] == 22.5
    assert data["classify"]["use_color"] is True
    assert data["reference"]["circle"]["selector"] == "smallest"
    with pytest.raises(ConfigError):
        apply_overrides({}, ["no_equals_sign"])


def test_denominations_file(tmp_path):
    (tmp_path / "d.yaml").write_text(
        "denominations:\n  - {id: z, label: Z, value: 2, diameter_mm: 22}\n")
    (tmp_path / "c.yaml").write_text("denominations_file: d.yaml\n")
    data = load_config_dict(tmp_path / "c.yaml")
    assert Config.from_dict(data).denominations[0].id == "z"


def test_missing_denominations_file(tmp_path):
    (tmp_path / "c.yaml").write_text("denominations_file: nope.yaml\n")
    with pytest.raises(ConfigError, match="does not exist"):
        load_config_dict(tmp_path / "c.yaml")


def test_missing_config_file():
    with pytest.raises(ConfigError, match="not found"):
        load_config("does/not/exist.yaml")

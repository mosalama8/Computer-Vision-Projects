import pytest

from bubblegrader.config import Config, apply_overrides, load_config
from bubblegrader.layout import (canonical_size, id_positions, marker_centres_mm, n_blocks,
                                 question_positions)
from bubblegrader.models import ConfigError


def test_defaults_valid(cfg):
    assert cfg.option_labels == "ABCDE"
    assert n_blocks(cfg.layout) == 2


def test_unknown_keys_rejected():
    with pytest.raises(ConfigError, match="Unknown top-level"):
        Config.from_dict({"gradng": {}})
    with pytest.raises(ConfigError, match="Unknown key"):
        Config.from_dict({"grading": {"mark_treshold": 0.5}})


def test_threshold_order_validated():
    with pytest.raises(ConfigError):
        Config.from_dict({"grading": {"faint_threshold": 0.6, "mark_threshold": 0.4}})


def test_overrides_applied():
    d = apply_overrides({}, ["grading.mark_threshold=0.5", "layout.title='Quiz 1'"])
    cfg = Config.from_dict(d)
    assert cfg.grading.mark_threshold == 0.5 and cfg.layout.title == "Quiz 1"
    with pytest.raises(ConfigError):
        apply_overrides({}, ["nonsense"])


def test_load_missing_file():
    with pytest.raises(ConfigError):
        load_config("/nonexistent.yaml")


def test_default_yaml_loads():
    cfg = load_config("config/default.yaml")
    assert cfg.layout.n_questions == 40


def test_layout_rejects_overflow():
    with pytest.raises(ConfigError, match="off the page"):
        Config.from_dict({"layout": {"n_questions": 100, "rows_per_block": 100}})
    with pytest.raises(ConfigError, match="width"):
        Config.from_dict({"layout": {"n_questions": 120, "rows_per_block": 20, "n_options": 5}})
    with pytest.raises(ConfigError, match="too close"):
        Config.from_dict({"layout": {"row_pitch_mm": 5.0}})


def test_positions_counts_and_order(cfg):
    L = cfg.layout
    qp = question_positions(L)
    assert len(qp) == L.n_questions * L.n_options
    # option letters go left to right, rows top to bottom, second block to the right of the first
    assert qp[(1, 0)][0] < qp[(1, 1)][0]
    assert qp[(1, 0)][1] < qp[(2, 0)][1]
    assert qp[(21, 0)][0] > qp[(1, 4)][0]
    assert qp[(21, 0)][1] == qp[(1, 0)][1]
    assert len(id_positions(L)) == L.id_digits * 10


def test_markers_and_canvas(cfg):
    tl, tr, br, bl = marker_centres_mm(cfg.layout)
    assert tl[0] == bl[0] and tr[0] == br[0] and tl[1] == tr[1]
    assert canonical_size(cfg.layout, 150) == (1240, 1754)

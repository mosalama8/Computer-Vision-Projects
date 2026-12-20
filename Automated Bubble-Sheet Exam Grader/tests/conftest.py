import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bubblegrader.config import Config                     # noqa: E402
from bubblegrader.key import parse_key_string               # noqa: E402
from bubblegrader.synthetic import (PhotoParams, fill_sheet, simulate_photo)  # noqa: E402
from bubblegrader.template import render_template           # noqa: E402

KEY_STRING = "ABCDE" * 8


@pytest.fixture(scope="session")
def cfg():
    return Config.from_dict({})


@pytest.fixture(scope="session")
def key(cfg):
    return parse_key_string(KEY_STRING, cfg)


@pytest.fixture(scope="session")
def blank(cfg):
    return render_template(cfg, 200)


@pytest.fixture
def make_photo(cfg, blank):
    """make_photo(answers, student_id, rotation=0, level params...) -> (photo, intended)"""
    def _make(answers, student_id="12345678", rotation=0.0, seed=0, perspective=0.02, noise=2.0,
              blur=0.6, canvas=(2000, 2800), light=0.1, **fill_kw):
        rng = np.random.default_rng(seed)
        sheet, intended, kinds = fill_sheet(cfg, answers, student_id, rng, 200, blank, **fill_kw)
        p = PhotoParams(canvas=canvas, rotation_deg=rotation, perspective=perspective, noise_sigma=noise,
                        blur_sigma=blur, light_gradient=light)
        return simulate_photo(sheet, p, rng), intended
    return _make


def key_answers(cfg, wrong=(), blank=()):
    """Answers equal to KEY_STRING except for the given questions."""
    out = {}
    for q in range(1, cfg.layout.n_questions + 1):
        a = KEY_STRING[q - 1]
        if q in blank:
            out[q] = ""
        elif q in wrong:
            out[q] = "A" if a != "A" else "B"
        else:
            out[q] = a
    return out

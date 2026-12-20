import cv2
import numpy as np
import pytest

from bubblegrader.models import RegistrationError
from bubblegrader.rectify import find_markers, rectify
from conftest import key_answers


def test_finds_markers_with_perspective(cfg, make_photo):
    photo, _ = make_photo(key_answers(cfg), rotation=4, perspective=0.03)
    quad = find_markers(photo, cfg)
    assert quad is not None and quad.shape == (4, 2)


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_orientation_is_resolved(cfg, make_photo, rot):
    """The big marker identifies the top-left whatever way up the photo is."""
    photo, _ = make_photo(key_answers(cfg), rotation=rot + 3)
    rect = rectify(photo, cfg)
    h, w = rect.gray.shape
    # In the canonical page the big marker is top-left: that corner patch must be darker than TR's patch.
    mm = cfg.rectify.work_dpi / 25.4
    def patch(cx, cy, half=3):
        x, y = int(cx * mm), int(cy * mm)
        return rect.gray[y - int(half * mm): y + int(half * mm), x - int(half * mm): x + int(half * mm)].mean()
    i = cfg.layout.marker_inset_mm
    assert patch(i, i) < 60 and patch(cfg.layout.page_w_mm - i, i) < 60
    big = rect.gray[int((i - 5.5) * mm): int((i + 5.5) * mm), int((i - 5.5) * mm): int((i + 5.5) * mm)]
    small_tr = rect.gray[int((i - 5.5) * mm): int((i + 5.5) * mm),
                         int((cfg.layout.page_w_mm - i - 5.5) * mm): int((cfg.layout.page_w_mm - i + 5.5) * mm)]
    assert (big < 100).mean() > (small_tr < 100).mean() + 0.1


def test_missing_marker_fails_with_advice(cfg, make_photo):
    photo, _ = make_photo(key_answers(cfg), rotation=0, perspective=0.0)
    quad = find_markers(photo, cfg)
    x, y = quad[2]                                   # paint over the bottom-right marker
    cv2.circle(photo, (int(x), int(y)), 90, (200, 200, 200), -1)
    with pytest.raises(RegistrationError, match="corner markers"):
        rectify(photo, cfg)


def test_blank_or_random_image_fails_cleanly(cfg):
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (1200, 900, 3), dtype=np.uint8)
    with pytest.raises(RegistrationError):
        rectify(noise, cfg)
    with pytest.raises(RegistrationError):
        rectify(np.full((1200, 900, 3), 255, np.uint8), cfg)


def test_low_resolution_rejected(cfg, make_photo):
    photo, _ = make_photo(key_answers(cfg), canvas=(2000, 2800))
    small = cv2.resize(photo, (360, 504), interpolation=cv2.INTER_AREA)
    with pytest.raises(RegistrationError, match="resolution|corner markers"):
        rectify(small, cfg)

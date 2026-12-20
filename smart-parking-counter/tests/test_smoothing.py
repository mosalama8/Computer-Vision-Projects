"""Temporal smoother, score/confidence mapping and stability monitor tests."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from parksense.config import DetectionConfig, SmoothingConfig, StabilityConfig
from parksense.detector import (
    STATE_FREE,
    STATE_OCCUPIED,
    STATE_UNCERTAIN,
    StabilityMonitor,
    TemporalSmoother,
    clip01,
    confidence_from_score,
    norm01,
    state_from_score,
)


# ----------------------------------------------------------------- score helpers
def test_clip_and_norm_helpers():
    assert clip01(-0.5) == 0.0 and clip01(0.5) == 0.5 and clip01(2.0) == 1.0
    assert norm01(0.0, 0.0, 1.0) == 0.0
    assert norm01(0.5, 0.0, 1.0) == 0.5
    assert norm01(2.0, 0.0, 1.0) == 1.0
    assert norm01(0.2, 0.2, 0.2) == 1.0, "degenerate range falls back to a threshold at high"
    assert norm01(0.1, 0.2, 0.2) == 0.0
    assert norm01(0.3, 0.2, 0.2) == 1.0


def test_state_from_score_thresholds_are_inclusive_at_extremes():
    detection = DetectionConfig()
    assert state_from_score(0.62, detection) == STATE_OCCUPIED
    assert state_from_score(0.619, detection) == STATE_UNCERTAIN
    assert state_from_score(0.381, detection) == STATE_UNCERTAIN
    assert state_from_score(0.38, detection) == STATE_FREE
    assert state_from_score(1.0, detection) == STATE_OCCUPIED
    assert state_from_score(0.0, detection) == STATE_FREE


def test_confidence_mapping_respects_state_semantics():
    detection = DetectionConfig()
    # Occupied: starts at 0.5 at the threshold and grows to 1.0.
    assert confidence_from_score(0.62, STATE_OCCUPIED, detection) == pytest.approx(0.5)
    assert confidence_from_score(1.0, STATE_OCCUPIED, detection) == pytest.approx(1.0)
    assert confidence_from_score(0.8, STATE_OCCUPIED, detection) > confidence_from_score(
        0.7, STATE_OCCUPIED, detection
    )
    # Free: starts at 0.5 at the threshold, 1.0 at score 0.
    assert confidence_from_score(0.38, STATE_FREE, detection) == pytest.approx(0.5)
    assert confidence_from_score(0.0, STATE_FREE, detection) == pytest.approx(1.0)
    # Uncertain is always reported below 0.5 (never decisive).
    for score in (0.38, 0.42, 0.5, 0.55, 0.619):
        confidence = confidence_from_score(score, STATE_UNCERTAIN, detection)
        assert 0.0 <= confidence < 0.5
    assert confidence_from_score(0.5, STATE_UNCERTAIN, detection) == pytest.approx(0.49)


# ----------------------------------------------------------------- smoother
def make_smoother(**overrides) -> TemporalSmoother:
    values = {"alpha": 0.5, "enter_frames": 3, "exit_frames": 4, "uncertain_after": 3}
    values.update(overrides)
    return TemporalSmoother(SmoothingConfig(**values), 0.62, 0.38)


def test_smoother_starts_uncertain_and_requires_enter_frames():
    smoother = make_smoother()
    results = [smoother.update(1.0) for _ in range(3)]
    assert [r.state for r in results] == [STATE_UNCERTAIN, STATE_UNCERTAIN, STATE_OCCUPIED]
    assert results[0].changed is False
    assert results[2].changed is True
    assert results[2].frames_in_state == 1, "frames_in_state resets on a transition"
    fourth = smoother.update(1.0)
    assert fourth.state == STATE_OCCUPIED and fourth.changed is False
    assert fourth.frames_in_state == 2


def test_smoother_ema_formula_matches_configured_alpha():
    smoother = make_smoother(alpha=0.25, enter_frames=10)
    first = smoother.update(1.0)
    assert first.ema == pytest.approx(1.0)
    second = smoother.update(0.0)
    assert second.ema == pytest.approx(0.75)
    third = smoother.update(0.0)
    assert third.ema == pytest.approx(0.5625)


def test_single_glitch_does_not_flip_a_committed_state():
    smoother = make_smoother()
    for _ in range(3):
        smoother.update(1.0)
    # One ambiguous frame after occupied: EMA decays but state stays occupied.
    result = smoother.update(0.0)
    assert result.state == STATE_OCCUPIED
    assert result.changed is False
    # Next high frame restores the streak and confirms the state again.
    assert smoother.update(1.0).state == STATE_OCCUPIED


def test_exit_requires_exit_frames_consecutive_low_scores():
    smoother = make_smoother()
    for _ in range(3):
        smoother.update(1.0)
    assert smoother.update(0.0).state == STATE_OCCUPIED  # EMA 0.5 -> ambiguous grace frame
    states = [smoother.update(0.0).state for _ in range(4)]
    assert states == [STATE_OCCUPIED, STATE_OCCUPIED, STATE_OCCUPIED, STATE_FREE]
    assert smoother.update(0.0).state == STATE_FREE


def test_persistent_ambiguous_signal_becomes_uncertain_from_occupied():
    smoother = make_smoother(alpha=0.5, enter_frames=2, exit_frames=2, uncertain_after=3)
    smoother.update(1.0)
    smoother.update(1.0)
    assert smoother.state == STATE_OCCUPIED
    states = [smoother.update(0.5).state for _ in range(5)]
    assert STATE_UNCERTAIN in states
    assert states[-1] == STATE_UNCERTAIN


def test_uncertain_can_resolve_to_either_state():
    occupied_from_uncertain = make_smoother(enter_frames=2)
    occupied_from_uncertain.update(0.5)  # stays uncertain
    occupied_from_uncertain.update(1.0)
    final = occupied_from_uncertain.update(1.0)
    assert final.state == STATE_OCCUPIED

    free_from_uncertain = make_smoother(exit_frames=2)
    free_from_uncertain.update(0.0)
    free_from_uncertain.update(0.0)
    final = free_from_uncertain.update(0.0)
    assert final.state == STATE_FREE


def test_smoothing_config_validation():
    with pytest.raises(ValidationError):
        SmoothingConfig(alpha=0.0)
    with pytest.raises(ValidationError):
        SmoothingConfig(enter_frames=0)
    with pytest.raises(ValidationError):
        SmoothingConfig(exit_frames=0)
    with pytest.raises(ValidationError):
        SmoothingConfig(uncertain_after=0)


# ----------------------------------------------------------------- stability
def textured(seed: int = 0, shape: tuple[int, int] = (180, 320)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gray = np.clip(128 + rng.normal(0, 40, size=shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def test_stability_first_frame_and_static_texture_is_stable():
    monitor = StabilityMonitor(StabilityConfig())
    first = monitor.update(textured(1))
    assert first.stable is True and first.blurred is False
    second = monitor.update(textured(1))
    assert second.stable is True
    assert second.shift_px == pytest.approx(0.0, abs=0.2)
    assert second.frame_diff == pytest.approx(0.0, abs=1e-6)
    assert second.blur_variance > 100


def test_stability_flags_blurred_frame():
    monitor = StabilityMonitor(StabilityConfig(blur_min_variance=50.0))
    result = monitor.update(np.full((180, 320), 128, dtype=np.uint8))
    assert result.blurred is True
    assert result.stable is False
    assert result.reason is not None and "blurred" in result.reason.lower()


def test_stability_motion_requires_unstable_frames_and_recovers():
    monitor = StabilityMonitor(StabilityConfig(unstable_frames=3, max_frame_diff=0.05))
    monitor.update(textured(1))
    # Different random frames produce a large mean absolute difference.
    results = [monitor.update(textured(seed)) for seed in (2, 3, 4)]
    assert [r.stable for r in results] == [True, True, False]
    assert results[-1].motion_detected is True
    assert "movement" in (results[-1].reason or "").lower()
    # Staying on the last frame recovers stability.
    recovers = monitor.update(textured(4))
    assert recovers.stable is True and recovers.motion_detected is False


def test_stability_detects_pixel_shift():
    monitor = StabilityMonitor(StabilityConfig(unstable_frames=1, max_frame_diff=1.0))
    base = textured(7, shape=(180, 320))
    # Slightly blurred, translated copy: low pixel diff but a clear phase shift.
    base = cv2.GaussianBlur(base, (5, 5), 0)
    monitor.update(base)
    shifted = cv2.warpAffine(base, np.float32([[1, 0, 5], [0, 1, 0]]), (320, 180), borderMode=cv2.BORDER_REFLECT)
    result = monitor.update(shifted)
    assert result.frame_diff < 0.08
    assert result.shift_px > 1.5
    assert result.motion_detected is True and result.stable is False


def test_stability_static_mode_ignores_motion_but_not_blur():
    monitor = StabilityMonitor(StabilityConfig(unstable_frames=1, max_frame_diff=0.01))
    monitor.update(textured(1), static=True)
    other = monitor.update(textured(99), static=True)
    assert other.motion_detected is False and other.stable is True
    blurred = monitor.update(np.full((180, 320), 128, dtype=np.uint8), static=True)
    assert blurred.static is True and blurred.blurred is True and blurred.stable is False


def test_stability_disabled_keeps_blur_check_only():
    monitor = StabilityMonitor(StabilityConfig(enabled=False, blur_min_variance=50.0))
    monitor.update(textured(1))
    result = monitor.update(textured(2))
    assert result.stable is True and result.motion_detected is False
    assert result.shift_px == 0.0 and result.frame_diff == 0.0
    blurred = monitor.update(np.full((180, 320), 128, dtype=np.uint8))
    assert blurred.stable is False and blurred.blurred is True


def test_stability_result_to_dict_rounds_values():
    result = StabilityMonitor(StabilityConfig()).update(textured(3))
    payload = result.to_dict()
    assert set(payload) == {
        "stable",
        "shift_px",
        "frame_diff",
        "blur_variance",
        "reason",
        "motion_detected",
        "blurred",
        "static",
    }
    assert payload["static"] is False

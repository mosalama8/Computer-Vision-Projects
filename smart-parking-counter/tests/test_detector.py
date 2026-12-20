"""Detector unit tests on a tiny synthetic scene.

These tests check *mechanics and invariants* (evidence fusion, missing-baseline
caps, warm-up, smoothing, stability gating, tiny/disabled bays), not real-world
accuracy.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import BAY_A, BAY_B, make_camera, make_frame

from parksense.config import BayConfig
from parksense.detector import (
    STATE_FREE,
    STATE_OCCUPIED,
    STATE_UNCERTAIN,
    OccupancyEngine,
    StabilityResult,
    compute_baseline_config,
)


def empty() -> np.ndarray:
    return make_frame(())


def with_a() -> np.ndarray:
    return make_frame(("A",))


def bay_map(result) -> dict[str, object]:
    return {bay.bay_id: bay for bay in result.bays}


# ----------------------------------------------------------------- baseline
def test_compute_baseline_config_records_geometry_and_stats():
    camera = make_camera("cam")
    baseline = compute_baseline_config(empty(), camera, path="baseline.png", sha256="abc123")
    assert baseline.path == "baseline.png"
    assert baseline.sha256 == "abc123"
    assert baseline.image_size == [320, 180]
    assert baseline.captured_at is not None and baseline.captured_at.tzinfo is not None
    assert set(baseline.bays) == {"A", "B"}
    for stats in baseline.bays.values():
        assert 0.0 <= stats.edge_mean <= 0.45, "empty bay baseline edge density should be low"
        assert stats.edge_std >= 0.002
    # Disabled bays are still measured (cheap) using the same geometry.
    camera_disabled = make_camera(
        "cam", bays=[BayConfig(id="A", polygon=BAY_A, enabled=False), BayConfig(id="B", polygon=BAY_B)]
    )
    assert set(compute_baseline_config(empty(), camera_disabled).bays) == {"A", "B"}


def test_compute_baseline_config_tiny_bay_gets_fallback_stats():
    from conftest import BAY_TINY

    camera = make_camera("cam", bays=[BayConfig(id="T", polygon=BAY_TINY)])
    baseline = compute_baseline_config(empty(), camera)
    assert baseline.bays["T"].edge_mean == 0.0
    assert baseline.bays["T"].edge_std == 0.005


# ------------------------------------------------------------------ stills
def test_still_image_with_baseline_classifies_occupied_and_free():
    camera = make_camera(
        "still",
        source_type="image",
        path="still_occupied.png",
        baseline_path="baseline.png",
    )
    engine = OccupancyEngine(camera, empty(), mode="image")
    result = engine.process(with_a(), timestamp="t0", smoothing=False)
    bays = bay_map(result)
    assert set(bays) == {"A", "B"}

    occupied = bays["A"]
    assert occupied.state == STATE_OCCUPIED
    assert occupied.score == pytest.approx(1.0)
    assert occupied.confidence >= 0.9
    assert occupied.evidence.edge_score > 0.5
    assert occupied.evidence.reference_score > 0.5
    assert occupied.evidence.reference_ratio > 0.15
    assert occupied.evidence.foreground_ratio is None, "MOG2 is video-only"
    assert occupied.evidence.sources == ["edge", "reference"]

    free = bays["B"]
    assert free.state == STATE_FREE
    assert free.score == pytest.approx(0.0)
    assert free.confidence == pytest.approx(1.0)
    assert free.evidence.edge_score == pytest.approx(0.0)
    assert free.evidence.reference_score == pytest.approx(0.0)

    assert result.mode == "image"
    assert result.baseline_used is True
    assert result.smoothing_active is False
    assert result.warmup_remaining == 0
    assert result.occupancy == {
        "occupied": 1,
        "free": 1,
        "uncertain": 0,
        "total": 2,
        "occupancy_pct": 50.0,
        "decisive_pct": 100.0,
    }
    assert result.image_size == (320, 180)

    # An empty frame makes both bays free.
    free_result = engine.process(empty(), timestamp="t1", smoothing=False)
    assert free_result.occupancy["occupied"] == 0
    assert free_result.occupancy["free"] == 2
    assert free_result.occupancy["occupancy_pct"] == 0.0


def test_still_image_without_baseline_uses_edge_only_and_caps_confidence():
    camera = make_camera(
        "still",
        source_type="image",
        path="still_occupied.png",
        detection={"edge_low": 0.01, "edge_high": 0.06},
    )
    engine = OccupancyEngine(camera, None, mode="image")
    assert engine.baseline_used is False
    result = engine.process(with_a(), smoothing=False)
    bays = bay_map(result)
    assert bays["A"].state == STATE_OCCUPIED
    assert bays["A"].evidence.sources == ["edge"]
    assert bays["A"].evidence.foreground_ratio is None
    assert bays["B"].state == STATE_FREE
    # Confidence is capped because no empty-lot reference is available.
    assert bays["A"].confidence == pytest.approx(0.65)
    assert bays["B"].confidence == pytest.approx(0.65)
    assert any("baseline" in note.lower() and "cap" in note.lower() for note in bays["A"].notes)
    assert result.baseline_used is False
    assert any("No empty-lot baseline is loaded" in note for note in result.notes)


def test_still_image_with_ambiguous_edge_density_is_uncertain_with_low_confidence():
    camera = make_camera(
        "still",
        source_type="image",
        path="still_occupied.png",
        detection={"edge_low": 0.01, "edge_high": 0.14},
    )
    engine = OccupancyEngine(camera, None, mode="image")
    result = engine.process(with_a(), smoothing=False)
    bay = bay_map(result)["A"]
    # Edge density ~0.075 maps to ~0.50 in [0.01, 0.14], between free 0.38 and occupied 0.62.
    assert bay.evidence.edge_score == pytest.approx(0.5, abs=0.05)
    assert bay.raw_state == STATE_UNCERTAIN
    assert bay.state == STATE_UNCERTAIN
    assert bay.confidence < 0.5


def test_configured_baseline_stats_are_recomputed_from_the_reference_image():
    # Bogus stored statistics would make bay A look permanently "very edgy" if
    # used directly; the engine must recompute them from the reference frame.
    camera = make_camera(
        "still",
        source_type="image",
        path="still_occupied.png",
        detection={
            "baseline": {
                "path": "baseline.png",
                "bays": {
                    "A": {"edge_mean": 0.9, "edge_std": 0.4},
                    "B": {"edge_mean": 0.9, "edge_std": 0.4},
                },
            }
        },
    )
    engine = OccupancyEngine(camera, empty(), mode="image")
    result = engine.process(with_a(), smoothing=False)
    bays = bay_map(result)
    assert bays["A"].state == STATE_OCCUPIED
    assert bays["B"].state == STATE_FREE


def test_baseline_of_different_resolution_is_resized_and_still_works():
    camera = make_camera(
        "still", source_type="image", path="still_occupied.png", baseline_path="baseline.png"
    )
    small_baseline = np.full((90, 160, 3), 92, dtype=np.uint8)
    engine = OccupancyEngine(camera, small_baseline, mode="image")
    result = engine.process(with_a(), smoothing=False)
    bays = bay_map(result)
    assert bays["A"].state == STATE_OCCUPIED
    assert result.image_size == (320, 180)


def test_illumination_normalization_keeps_uniform_brightness_change_free():
    camera = make_camera(
        "still", source_type="image", path="still_occupied.png", baseline_path="baseline.png"
    )
    engine = OccupancyEngine(camera, empty(), mode="image")
    brighter = np.clip(empty().astype(np.int32) + 22, 0, 255).astype(np.uint8)
    result = engine.process(brighter, smoothing=False)
    bays = bay_map(result)
    assert bays["A"].state == STATE_FREE and bays["B"].state == STATE_FREE
    assert bays["A"].evidence.reference_ratio < 0.03
    # With normalization disabled the same brightness shift leaks into the diff.
    camera_raw = make_camera(
        "still",
        source_type="image",
        path="still_occupied.png",
        baseline_path="baseline.png",
        detection={"illumination_normalize": False},
    )
    raw_result = OccupancyEngine(camera_raw, empty(), mode="image").process(brighter, smoothing=False)
    raw_a = bay_map(raw_result)["A"]
    assert raw_a.evidence.reference_ratio > bays["A"].evidence.reference_ratio


# ------------------------------------------------------------------- video
def test_video_mode_waits_for_temporal_evidence_before_committing():
    camera = make_camera("cam", path="clip.avi", baseline_path="baseline.png")
    engine = OccupancyEngine(camera, empty(), mode="video")
    states_a, states_b = [], []
    for index in range(6):
        result = engine.process(with_a(), frame_index=index, timestamp=f"f{index}")
        states_a.append(bay_map(result)["A"].state)
        states_b.append(bay_map(result)["B"].state)
        if index == 0:
            assert bay_map(result)["A"].raw_state == STATE_OCCUPIED
            assert result.smoothing_active is True
            assert "foreground" in bay_map(result)["A"].evidence.sources
    assert states_a[:3] == [STATE_UNCERTAIN, STATE_UNCERTAIN, STATE_UNCERTAIN]
    assert states_a[3:] == [STATE_OCCUPIED, STATE_OCCUPIED, STATE_OCCUPIED]
    assert states_b[3:] == [STATE_FREE, STATE_FREE, STATE_FREE]


def test_video_smoothing_can_be_disabled_per_call():
    camera = make_camera("cam", path="clip.avi", baseline_path="baseline.png")
    engine = OccupancyEngine(camera, empty(), mode="video")
    result = engine.process(with_a(), smoothing=False)
    assert result.smoothing_active is False
    assert bay_map(result)["A"].state == STATE_OCCUPIED
    assert bay_map(result)["B"].state == STATE_FREE
    assert bay_map(result)["A"].frames_in_state == 1


def test_video_transition_from_occupied_to_free_respects_exit_frames():
    camera = make_camera("cam", path="clip.avi", baseline_path="baseline.png")
    # Smoothing in conftest: alpha 0.4, enter 4, exit 4.
    engine = OccupancyEngine(camera, empty(), mode="video")
    for _ in range(5):
        engine.process(with_a(), smoothing=True)
    assert engine.process(with_a(), smoothing=True).bays[0].state == STATE_OCCUPIED
    states = [bay_map(engine.process(empty(), smoothing=True))["A"].state for _ in range(5)]
    # One ambiguous EMA frame, three low frames that are not yet enough, then free.
    assert states == [STATE_OCCUPIED, STATE_OCCUPIED, STATE_OCCUPIED, STATE_OCCUPIED, STATE_FREE]


def test_no_baseline_video_warms_up_then_caps_confidence():
    camera = make_camera(
        "cam",
        path="clip.avi",
        detection={"warmup_frames": 3, "edge_low": 0.01, "edge_high": 0.06},
    )
    engine = OccupancyEngine(camera, None, mode="video")
    warm = [engine.process(with_a(), frame_index=i) for i in range(3)]
    for index, result in enumerate(warm):
        # warmup_remaining is reported after the in-flight warm-up frame is consumed.
        assert result.warmup_remaining == max(0, 3 - 1 - index)
        bay = bay_map(result)["A"]
        assert bay.state == STATE_UNCERTAIN
        assert bay.reason == "Warming up the background model"
        assert bay.confidence <= 0.2
        assert any("warming up" in note.lower() for note in result.notes)
    after = engine.process(with_a(), frame_index=3)
    assert after.warmup_remaining == 0
    bay = bay_map(after)["A"]
    assert bay.reason is None
    assert bay.state == STATE_OCCUPIED
    assert bay.confidence == pytest.approx(0.80), "no-baseline edge+MOG2 confidence is capped"
    assert bay.evidence.foreground_ratio is not None
    free = bay_map(after)["B"]
    assert free.state == STATE_FREE and free.confidence == pytest.approx(0.80)
    assert any("No empty-lot baseline: edge + MOG2" in note for note in bay.notes)


def test_low_foreground_alone_never_proves_a_bay_is_free():
    # Even with no baseline and an already-learned background model, the edge
    # evidence drives the decision; foreground is a boost only.
    camera = make_camera(
        "cam",
        path="clip.avi",
        detection={
            "warmup_frames": 0,
            "edge_low": 0.01,
            "edge_high": 0.06,
            "weight_foreground": 0.3,
            "weight_edge": 0.45,
        },
    )
    engine = OccupancyEngine(camera, None, mode="video")
    result = engine.process(with_a(), smoothing=False)
    bay = bay_map(result)["A"]
    assert bay.state == STATE_OCCUPIED
    # Base edge score is 1.0; the fused score cannot exceed 1.0 regardless of MOG2.
    assert bay.instant_score <= 1.0
    assert bay.instant_score >= bay.evidence.edge_score


def test_stability_failure_forces_uncertain_but_keeps_raw_state():
    camera = make_camera(
        "still", source_type="image", path="still_occupied.png", baseline_path="baseline.png"
    )
    engine = OccupancyEngine(camera, empty(), mode="image")
    unstable = StabilityResult(stable=False, reason="Camera movement detected", motion_detected=True)
    result = engine.process(with_a(), stability=unstable, smoothing=False)
    bays = bay_map(result)
    assert bays["A"].raw_state == STATE_OCCUPIED
    assert bays["A"].state == STATE_UNCERTAIN
    assert bays["A"].reason == "Camera movement detected"
    assert bays["A"].confidence <= 0.2
    assert bays["B"].state == STATE_UNCERTAIN
    assert result.occupancy["uncertain"] == 2
    assert result.stability.stable is False


def test_tiny_and_disabled_bays():
    from conftest import BAY_TINY

    bays = [
        BayConfig(id="A", polygon=BAY_A),
        BayConfig(id="TINY", polygon=BAY_TINY),
        BayConfig(id="OFF", polygon=BAY_B, enabled=False),
    ]
    camera = make_camera(
        "still",
        source_type="image",
        path="still_occupied.png",
        bays=bays,
        baseline_path="baseline.png",
    )
    engine = OccupancyEngine(camera, empty(), mode="image")
    result = engine.process(with_a(), smoothing=False)
    bay_ids = [bay.bay_id for bay in result.bays]
    assert bay_ids == ["A", "TINY"], "disabled bays are not evaluated"
    tiny = bay_map(result)["TINY"]
    assert tiny.state == STATE_UNCERTAIN
    assert "smaller than min_bay_area_px" in (tiny.reason or "")
    assert tiny.confidence <= 0.2
    assert result.occupancy["total"] == 2
    assert result.occupancy["uncertain"] == 1
    assert bay_map(result)["A"].state == STATE_OCCUPIED


def test_no_enabled_bays_and_reset_behavior():
    camera = make_camera("still", source_type="image", path="still_occupied.png", bays=[])
    engine = OccupancyEngine(camera, None, mode="image")
    result = engine.process(with_a(), smoothing=False)
    assert result.bays == []
    assert result.occupancy["total"] == 0 and result.occupancy["occupancy_pct"] == 0.0
    assert any("No enabled bays" in note for note in result.notes)

    camera = make_camera("cam", path="clip.avi", baseline_path="baseline.png")
    video_engine = OccupancyEngine(camera, empty(), mode="video")
    for _ in range(4):
        last = video_engine.process(with_a(), smoothing=True)
    assert bay_map(last)["A"].state == STATE_OCCUPIED
    video_engine.reset()
    after_reset = video_engine.process(with_a(), smoothing=True)
    assert bay_map(after_reset)["A"].state == STATE_UNCERTAIN, "reset clears hysteresis state"


def test_frame_and_bay_serialisation_contract():
    camera = make_camera(
        "still", source_type="image", path="still_occupied.png", baseline_path="baseline.png"
    )
    result = OccupancyEngine(camera, empty(), mode="image").process(with_a(), smoothing=False)
    payload = result.to_dict()
    assert set(payload) == {
        "timestamp",
        "frame_index",
        "mode",
        "bays",
        "occupancy",
        "stability",
        "processing_ms",
        "baseline_used",
        "smoothing_active",
        "warmup_remaining",
        "image_size",
        "notes",
    }
    bay = payload["bays"][0]
    assert set(bay) == {
        "id",
        "name",
        "state",
        "confidence",
        "score",
        "instant_score",
        "raw_state",
        "evidence",
        "reason",
        "notes",
        "frames_in_state",
        "since",
    }
    assert set(bay["evidence"]) == {
        "edge_density",
        "edge_score",
        "foreground_ratio",
        "foreground_score",
        "reference_ratio",
        "reference_score",
        "sources",
    }
    assert payload["mode"] == "image"
    assert payload["timestamp"] == result.timestamp


def test_engine_handles_frame_resolution_change_by_reconfiguring():
    camera = make_camera(
        "still", source_type="image", path="still_occupied.png", baseline_path="baseline.png"
    )
    engine = OccupancyEngine(camera, empty(), mode="image")
    first = engine.process(with_a(), smoothing=False)
    assert first.image_size == (320, 180)
    # Feeding another 320x180 frame keeps configuration; a resized frame rebuilds masks.
    import cv2

    bigger = cv2.resize(with_a(), (480, 270), interpolation=cv2.INTER_LINEAR)
    engine._configure(bigger.shape)
    # Changing resolution rebuilds masks (and resets temporal hysteresis state).
    first_after = engine.process(bigger, smoothing=True)
    assert first_after.image_size == (480, 270)
    assert first_after.bays[0].evidence.edge_density > 0.0
    assert bay_map(first_after)["A"].state == STATE_UNCERTAIN
    # Returning to the source resolution reconfigures the engine again.
    settled = [engine.process(with_a(), smoothing=True) for _ in range(4)]
    assert settled[-1].image_size == (320, 180)
    assert bay_map(settled[-1])["A"].state == STATE_OCCUPIED
    assert bay_map(settled[-1])["B"].state == STATE_FREE

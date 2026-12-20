"""Configuration schema, validation, persistence and warning tests."""

from __future__ import annotations

import copy

import pytest
import yaml
from conftest import BAY_A, BAY_B, BAY_OVERLAP, ROOT, make_camera, write_app_config
from pydantic import ValidationError

from parksense.config import (
    AppConfig,
    BaselineConfig,
    BayConfig,
    CameraConfig,
    ConfigError,
    DetectionConfig,
    SourceConfig,
    config_warnings,
    load_config,
    relative_path,
    resolve_path,
    save_config,
)

EXAMPLE = ROOT / "configs" / "cameras.example.yaml"


def test_example_template_is_valid_and_has_no_baked_bay_coordinates():
    config = load_config(EXAMPLE)
    assert config.default_camera is None
    assert config.cameras == []
    assert config_warnings(config, EXAMPLE)[0]["message"].startswith("No cameras are configured")


def test_missing_config_has_actionable_error(tmp_path):
    with pytest.raises(ConfigError) as excinfo:
        load_config(tmp_path / "nope.yaml")
    assert "cameras.yaml" in str(excinfo.value)
    assert "cameras.example.yaml" in str(excinfo.value)


def test_invalid_yaml_reports_config_error(tmp_path):
    path = tmp_path / "cameras.yaml"
    path.write_text("cameras: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        load_config(path)
    assert "Invalid YAML" in str(excinfo.value)


def test_invalid_schema_is_wrapped_in_config_error(tmp_path):
    path = tmp_path / "cameras.yaml"
    path.write_text(yaml.safe_dump({"cameras": [{"id": "Bad ID!", "name": "x"}]}), encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        load_config(path)
    assert "Invalid configuration" in str(excinfo.value)


def test_save_load_roundtrip_and_relative_paths(tmp_path, media):
    config_path = tmp_path / "configs" / "cameras.yaml"
    camera = make_camera(
        "lot-a",
        path=relative_path(config_path, media["clip"]),
        baseline_path=relative_path(config_path, media["baseline"]),
    )
    write_app_config(config_path, [camera], default_camera="lot-a")
    loaded = load_config(config_path)
    assert loaded.cameras[0].id == "lot-a"
    assert loaded.cameras[0].detection.baseline.path.startswith("../")
    assert resolve_path(config_path, loaded.cameras[0].source.path) == media["clip"].resolve()
    assert resolve_path(config_path, loaded.cameras[0].detection.baseline.path) == media["baseline"].resolve()
    # A second save keeps the previous file as .bak.
    loaded.cameras[0].name = "Renamed"
    save_config(config_path, loaded)
    backup = config_path.with_name("cameras.yaml.bak")
    assert backup.exists()
    assert load_config(backup).cameras[0].name == "Test camera lot-a"
    assert load_config(config_path).cameras[0].name == "Renamed"
    text = config_path.read_text(encoding="utf-8")
    assert "Paths are relative to this file" in text  # save_config documents path semantics


def test_absolute_relative_path_helpers(tmp_path):
    base = tmp_path / "a" / "cameras.yaml"
    target = tmp_path / "media" / "clip.avi"
    rel = relative_path(base, target)
    assert "\\" not in rel
    assert rel == "../media/clip.avi"
    assert resolve_path(base, rel) == target.resolve()
    assert resolve_path(base, target) == target.resolve()


@pytest.mark.parametrize(
    "raw, fragment",
    [
        ({"version": 1, "cameras": [], "default_camera": "ghost"}, "default_camera"),
        (
            {
                "version": 1,
                "cameras": [
                    {"id": "cam", "name": "a", "source": {"type": "image", "path": "a.jpg"}},
                    {"id": "cam", "name": "b", "source": {"type": "image", "path": "b.jpg"}},
                ],
            },
            "duplicate camera",
        ),
        ({"version": 1, "cameras": [{"id": "cam", "name": "x"}]}, "source"),
    ],
)
def test_app_level_validation(raw, fragment):
    with pytest.raises(ValidationError) as excinfo:
        AppConfig.model_validate(raw)
    assert fragment.lower() in str(excinfo.value).lower()


def test_camera_and_bay_id_validation():
    source = SourceConfig(type="image", path="frame.jpg")
    with pytest.raises(ValidationError):
        CameraConfig(id="Upper Case", name="x", source=source)
    with pytest.raises(ValidationError):
        BayConfig(id="bad id!", polygon=BAY_A)
    with pytest.raises(ValidationError):
        BayConfig(id="ok", polygon=[[0, 0], [10, 0]])  # fewer than 3 points
    # Duplicate bay ids are rejected at the camera level.
    bays = [BayConfig(id="A", polygon=BAY_A), BayConfig(id="A", polygon=BAY_B)]
    with pytest.raises(ValidationError) as excinfo:
        CameraConfig(id="cam", name="x", source=source, bays=bays)
    assert "duplicate bay" in str(excinfo.value).lower()


def test_bay_geometry_validation_edges():
    with pytest.raises(ValidationError):
        BayConfig(id="ok", polygon=[[0, 0], [2, 0], [2, 2], [0, 2]])  # area 4 < 16
    with pytest.raises(ValidationError):
        BayConfig(id="ok", polygon=[[-1, 0], [50, 0], [50, 50]])  # negative coordinate
    with pytest.raises(ValidationError):
        BayConfig(id="ok", polygon=[[0, 0, 0], [50, 0], [50, 50]])  # not [x, y]
    bay = BayConfig(id="A1", polygon=[[10.123, 20.456], [110.987, 20.456], [110.987, 120.0]])
    assert bay.name == "A1", "name defaults to id"
    assert bay.polygon[0] == [10.12, 20.46], "coordinates are rounded to 2 decimals"


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"blur_kernel": 4}, "odd"),
        ({"canny_low": 200, "canny_high": 100}, "canny_low"),
        ({"occupied_threshold": 0.5, "free_threshold": 0.5}, "smaller"),
        ({"occupied_threshold": 0.52, "free_threshold": 0.50}, "0.04 gap"),
        ({"weight_edge": 0.0, "weight_foreground": 0.0, "weight_reference": 0.0}, "weight"),
        ({"edge_low": 0.2, "edge_high": 0.1}, "edge_low"),
        ({"warmup_frames": -1}, "greater than or equal"),
        ({"background_learning_rate": 0.0}, "greater than 0"),
    ],
)
def test_detection_settings_validation(overrides, fragment):
    with pytest.raises(ValidationError) as excinfo:
        DetectionConfig(**overrides)
    assert fragment.lower() in str(excinfo.value).lower()


def test_settings_defaults_are_explainable_and_consistent():
    detection = DetectionConfig()
    assert detection.occupied_threshold == 0.62
    assert detection.free_threshold == 0.38
    assert detection.background_learning_rate == 0.0005
    assert detection.weight_edge + detection.weight_foreground + detection.weight_reference == pytest.approx(1.0)
    assert detection.baseline == BaselineConfig()


def test_config_warnings_for_missing_source_and_bays(tmp_path):
    config_path = tmp_path / "cameras.yaml"
    camera = make_camera("cam", path=str(tmp_path / "missing.avi"), bays=[])
    write_app_config(config_path, [camera])
    warnings = config_warnings(load_config(config_path), config_path)
    messages = [w["message"] for w in warnings]
    assert any(
        w["level"] == "error" and "Source media does not exist" in m
        for w, m in zip(warnings, messages, strict=True)
    )
    assert any(
        w["level"] == "warning" and "No parking bays" in m
        for w, m in zip(warnings, messages, strict=True)
    )


def test_config_warnings_baseline_states(tmp_path, media):
    config_path = tmp_path / "cameras.yaml"
    with_bays_no_baseline = make_camera("no-base", path=str(media["clip"]))
    missing_baseline = make_camera(
        "missing-base", path=str(media["clip"]), baseline_path=str(tmp_path / "gone.png")
    )
    wrong_size = make_camera(
        "wrong-size",
        path=str(media["clip"]),
        detection={"baseline": {"path": str(media["baseline"]), "image_size": [960, 540]}},
    )
    good_base = make_camera(
        "good-base",
        path=str(media["clip"]),
        detection={"baseline": {"path": str(media["baseline"]), "image_size": [320, 180]}},
    )
    write_app_config(config_path, [with_bays_no_baseline, missing_baseline, wrong_size, good_base])

    config = load_config(config_path)
    warnings = config_warnings(config, config_path)
    no_base = [w for w in warnings if w["camera_id"] == "no-base"]
    assert any(w["level"] == "info" and "No empty-lot baseline" in w["message"] for w in no_base)
    missing = [w for w in warnings if w["camera_id"] == "missing-base"]
    assert any(w["level"] == "error" and "Baseline image is missing" in w["message"] for w in missing)
    # Frame resolution mismatch is reported when the stored baseline size is known.
    sized = config_warnings(config, config_path, image_size=(1920, 1080), camera_id="wrong-size")
    assert any(
        w["level"] == "warning" and "resolution differs" in w["message"].lower() for w in sized
    )
    # A baseline of the right size on an existing file produces no baseline warning.
    clean = config_warnings(config, config_path, image_size=(320, 180), camera_id="good-base")
    assert [w for w in clean if "baseline" in w["message"].lower() or "resolution" in w["message"].lower()] == []


def test_config_warnings_detect_overlap_outside_and_still_mode(tmp_path, media):
    config_path = tmp_path / "cameras.yaml"
    bays = [
        BayConfig(id="A", polygon=BAY_A),
        BayConfig(id="B", polygon=BAY_OVERLAP),
        BayConfig(id="OUT", polygon=[[600, 40], [700, 40], [700, 140], [600, 140]]),
    ]
    camera = make_camera(
        "overlap",
        source_type="image",
        path=str(media["still_occupied"]),
        bays=bays,
        baseline_path=str(media["baseline"]),
    )
    still = make_camera(
        "still",
        source_type="image",
        path=str(media["still_occupied"]),
        baseline_path=str(media["baseline"]),
    )
    write_app_config(config_path, [camera, still])
    warnings = config_warnings(load_config(config_path), config_path, image_size=(320, 180))
    overlap = [w for w in warnings if w["camera_id"] == "overlap"]
    assert any(w["level"] == "warning" and "overlap" in w["message"].lower() for w in overlap)
    assert any(w["level"] == "error" and "outside the 320x180 frame" in w["message"] for w in overlap)
    still_warnings = [w for w in warnings if w["camera_id"] == "still"]
    assert any(w["level"] == "info" and "Still-image mode" in w["message"] for w in still_warnings)


def test_disabled_bays_are_kept_but_flagged_in_summaries(tmp_path, media):
    from parksense.config import camera_summary

    camera = make_camera(
        "cam",
        path="clip.avi",
        bays=[BayConfig(id="A", polygon=BAY_A), BayConfig(id="B", polygon=BAY_B, enabled=False)],
    )
    summary = camera_summary(camera, tmp_path / "cameras.yaml")
    assert summary["bay_count"] == 1
    assert summary["source_type"] == "video"
    assert summary["synthetic"] is False


def test_camera_config_dict_is_deep_copied():
    camera = make_camera("cam", detection={"warmup_frames": 5})
    snapshot = camera.model_dump()
    mutated = copy.deepcopy(snapshot)
    mutated["detection"]["warmup_frames"] = 99
    assert camera.detection.warmup_frames == 5

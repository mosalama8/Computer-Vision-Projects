"""End-to-end evaluation tool tests: labels, metrics, reports and warnings."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from conftest import make_camera, write_app_config

from parksense.evaluation import run_evaluation


def dump(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def video_labels(camera_id: str = "vid", frames=None, kind="video") -> dict:
    return {
        "camera_id": camera_id,
        "kind": kind,
        "notes": "Unit-test labels for the tiny synthetic scene.",
        "frames": frames
        if frames is not None
        else [
            {"frame_index": 10, "bays": {"A": "occupied", "B": "free"}},
            {"frame_index": 11, "bays": {"A": "occupied", "B": "free"}},
        ],
    }


@pytest.fixture
def setup(tmp_path, media):
    config_path = tmp_path / "configs" / "cameras.yaml"
    cameras = [
        make_camera(
            "vid",
            path=str(media["clip"]),
            baseline_path=str(media["baseline"]),
            synthetic=True,
        ),
        make_camera(
            "vid-nobase",
            path=str(media["clip"]),
            baseline_path=str(tmp_path / "missing-baseline.png"),
        ),
        make_camera(
            "still",
            source_type="image",
            path=str(media["still_occupied"]),
            baseline_path=str(media["baseline"]),
        ),
        make_camera("still-nobase", source_type="image", path=str(media["still_occupied"])),
    ]
    write_app_config(config_path, cameras, default_camera="vid")
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    return {"config": config_path, "labels_dir": labels_dir, "media": media, "tmp": tmp_path}


def test_video_evaluation_perfect_labels_and_report_files(setup):
    labels_path = dump(setup["labels_dir"] / "video.json", video_labels())
    out_path = setup["tmp"] / "reports" / "eval.json"
    report = run_evaluation(setup["config"], "vid", labels_path, out_path, reproduce_command="custom cmd")

    assert report["camera_id"] == "vid"
    assert report["camera_synthetic"] is True
    assert report["kind"] == "video"
    assert report["smoothing"] == "on"
    assert report["baseline_used"] is True
    assert report["labels_used_for_tuning"] is False, "labels must never feed back into tuning"
    assert report["frames_evaluated"] == 2
    assert report["bay_labels_evaluated"] == 4
    assert report["warnings"] == []
    overall = report["metrics"]["overall"]
    assert overall["total_labels"] == 4
    assert overall["accuracy_decisive"] == 1.0
    assert overall["accuracy_strict"] == 1.0
    assert overall["coverage"] == 1.0
    assert overall["uncertain_rate"] == 0.0
    assert overall["confusion_matrix"]["matrix"] == [[2, 0, 0], [0, 2, 0]]
    assert overall["classes"]["occupied"]["support"] == 2
    assert overall["classes"]["free"]["support"] == 2
    assert set(report["per_bay"]) == {"A", "B"}
    assert report["reproduce_command"] == "custom cmd"
    assert "smoothing" not in json.loads(out_path.read_text(encoding="utf-8"))["reproduce_command"]
    # Markdown report sits next to the JSON and carries the synthetic caveat.
    markdown_path = out_path.with_suffix(".md")
    assert markdown_path.exists()
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Synthetic data warning" in markdown
    assert "custom cmd" in markdown
    assert "| occupied | 2 | 0 | 0 |" in markdown
    assert "Bay-level labels scored: 4" in markdown


def test_evaluation_uses_default_command_and_no_smoothing_flag(setup):
    labels_path = dump(setup["labels_dir"] / "video.json", video_labels())
    report = run_evaluation(setup["config"], "vid", labels_path, smoothing=False)
    assert report["smoothing"] == "off"
    assert "--no-smoothing" in report["reproduce_command"]
    assert "--camera vid" in report["reproduce_command"]
    assert report["labels_sha256"] is not None and len(report["labels_sha256"]) == 64


def test_smoothing_matters_on_the_first_frame(setup):
    first_frame = video_labels(
        frames=[{"frame_index": 0, "bays": {"A": "occupied", "B": "free"}}]
    )
    labels_path = dump(setup["labels_dir"] / "first.json", first_frame)

    smoothed = run_evaluation(setup["config"], "vid", labels_path, smoothing=True)
    overall = smoothed["metrics"]["overall"]
    # The hysteresis state machine starts "uncertain" and needs enter/exit frames.
    assert overall["uncertain_predictions"] == 2
    assert overall["coverage"] == 0.0
    assert overall["accuracy_decisive"] is None
    assert overall["accuracy_strict"] == 0.0
    assert overall["confusion_matrix"]["matrix"] == [[0, 0, 1], [0, 0, 1]]

    raw = run_evaluation(setup["config"], "vid", labels_path, smoothing=False)
    raw_overall = raw["metrics"]["overall"]
    assert raw_overall["accuracy_decisive"] == 1.0
    assert raw_overall["coverage"] == 1.0
    assert raw_overall["confusion_matrix"]["matrix"] == [[1, 0, 0], [0, 1, 0]]


def test_unlabeled_and_unknown_bays_are_skipped_with_a_warning(setup):
    frames = [
        {"frame_index": 10, "bays": {"A": "occupied", "B": "unlabeled"}},
        {"frame_index": 11, "bays": {"A": "occupied", "B": "free", "Z": "free"}},
    ]
    labels_path = dump(setup["labels_dir"] / "partial.json", video_labels(frames=frames))
    report = run_evaluation(setup["config"], "vid", labels_path)
    assert report["bay_labels_evaluated"] == 3
    assert report["metrics"]["overall"]["total_labels"] == 3
    assert any("unknown or disabled bay 'Z'" in w for w in report["warnings"])
    # Only bay A has occupied ground truth here.
    assert report["metrics"]["overall"]["classes"]["occupied"]["support"] == 2
    assert report["metrics"]["overall"]["classes"]["free"]["support"] == 1


def test_labels_outside_clip_and_timestamp_labels(setup):
    # Frames 40..47 exist (48-frame clip); frame 100 does not.
    frames = [
        {"frame_index": 40, "bays": {"A": "occupied", "B": "free"}},
        {"frame_index": 100, "bays": {"A": "occupied", "B": "free"}},
    ]
    labels_path = dump(setup["labels_dir"] / "beyond.json", video_labels(frames=frames))
    report = run_evaluation(setup["config"], "vid", labels_path)
    assert report["frames_evaluated"] == 1
    assert report["bay_labels_evaluated"] == 2
    assert any("beyond the decoded video" in w for w in report["warnings"])

    # A timestamp can identify a frame: 2.5s at 12 fps -> frame 30.
    timestamp_frames = [{"timestamp": 2.5, "bays": {"A": "occupied", "B": "free"}}]
    labels_path = dump(setup["labels_dir"] / "timestamp.json", video_labels(frames=timestamp_frames))
    report = run_evaluation(setup["config"], "vid", labels_path)
    assert report["frames_evaluated"] == 1
    assert report["metrics"]["overall"]["accuracy_decisive"] == 1.0

    # Only out-of-range labels -> nothing to score -> explicit error.
    empty_labels = dump(
        setup["labels_dir"] / "only-far.json",
        video_labels(frames=[{"frame_index": 500, "bays": {"A": "occupied"}}]),
    )
    with pytest.raises(ValueError) as excinfo:
        run_evaluation(setup["config"], "vid", empty_labels)
    assert "No labelled bay predictions" in str(excinfo.value)


@pytest.mark.parametrize(
    "frames, fragment",
    [
        ([{"frame_index": 10, "bays": {"A": "occupied"}}, {"frame_index": 10, "bays": {"A": "free"}}], "Duplicate"),
        ([{"frame_index": -1, "bays": {"A": "occupied"}}], "Negative"),
        ([{"bays": {"A": "occupied"}}], "frame_index"),
        ([{"frame_index": 10, "bays": {"A": "parked"}}], "Invalid label"),
        ([], "no 'frames'"),
    ],
)
def test_malformed_video_labels_raise_clear_errors(setup, frames, fragment):
    labels_path = dump(setup["labels_dir"] / "bad.json", video_labels(frames=frames))
    with pytest.raises(ValueError) as excinfo:
        run_evaluation(setup["config"], "vid", labels_path)
    assert fragment.lower() in str(excinfo.value).lower()


def test_labels_for_a_different_camera_are_rejected(setup):
    labels_path = dump(setup["labels_dir"] / "other.json", video_labels(camera_id="other-camera"))
    with pytest.raises(ValueError) as excinfo:
        run_evaluation(setup["config"], "vid", labels_path)
    assert "other-camera" in str(excinfo.value)


def test_missing_labels_file_and_unknown_camera(setup):
    with pytest.raises(FileNotFoundError):
        run_evaluation(setup["config"], "vid", setup["labels_dir"] / "missing.json")
    labels_path = dump(setup["labels_dir"] / "ok.json", video_labels())
    with pytest.raises(ValueError) as excinfo:
        run_evaluation(setup["config"], "ghost", labels_path)
    assert "ghost" in str(excinfo.value)


def test_missing_baseline_warns_and_clears_baseline_used_flag(setup):
    frames = [{"frame_index": 20, "bays": {"A": "occupied", "B": "free"}}]
    labels_path = dump(setup["labels_dir"] / "nobase.json", video_labels(camera_id="vid-nobase", frames=frames))
    report = run_evaluation(setup["config"], "vid-nobase", labels_path)
    assert report["baseline_used"] is False
    assert any("Baseline image could not be loaded" in w for w in report["warnings"])
    assert report["metrics"]["overall"]["total_labels"] == 2


def test_kind_mismatch_between_labels_and_camera(setup):
    labels_path = dump(setup["labels_dir"] / "video-on-still.json", video_labels(camera_id="still"))
    with pytest.raises(ValueError) as excinfo:
        run_evaluation(setup["config"], "still", labels_path, kind="video")
    assert "video" in str(excinfo.value).lower()
    assert "source.type" in str(excinfo.value)


def test_still_image_evaluation_with_relative_and_absolute_items(setup):
    labels_dir = setup["labels_dir"]
    shutil.copy(setup["media"]["still_occupied"], labels_dir / "local_still.png")
    labels = {
        "camera_id": "still",
        "kind": "images",
        "notes": "Still-image test labels.",
        "items": [
            {"image": "local_still.png", "bays": {"A": "occupied", "B": "free"}},
            {"image": str(setup["media"]["still_free"]), "bays": {"A": "free", "B": "free"}},
        ],
    }
    labels_path = dump(labels_dir / "images.json", labels)
    out_path = setup["tmp"] / "reports" / "still.json"
    report = run_evaluation(setup["config"], "still", labels_path, out_path)
    assert report["kind"] == "images"
    assert report["smoothing"] == "not applicable (still images)"
    assert report["baseline_used"] is True
    assert report["frames_evaluated"] == 2
    assert report["bay_labels_evaluated"] == 4
    overall = report["metrics"]["overall"]
    assert overall["accuracy_decisive"] == 1.0
    assert overall["confusion_matrix"]["matrix"] == [[1, 0, 0], [0, 3, 0]]
    assert out_path.exists() and out_path.with_suffix(".md").exists()
    markdown = out_path.with_suffix(".md").read_text(encoding="utf-8")
    assert "Dataset notes:** Still-image test labels." in markdown
    assert "not applicable (still images)" in markdown


def test_still_image_evaluation_skips_missing_images_and_rejects_empty_results(setup):
    labels = {
        "camera_id": "still-nobase",
        "kind": "images",
        "items": [
            {"image": "does_not_exist.png", "bays": {"A": "free"}},
            {"image": str(setup["media"]["still_occupied"]), "bays": {"A": "occupied", "B": "free"}},
        ],
    }
    labels_path = dump(setup["labels_dir"] / "images-missing.json", labels)
    report = run_evaluation(setup["config"], "still-nobase", labels_path)
    assert report["frames_evaluated"] == 1
    assert any("Skipped labelled image does_not_exist.png" in w for w in report["warnings"])
    # Image items need an "image" key; bays missing entirely score zero labels.
    bad = dump(
        setup["labels_dir"] / "images-noimage.json",
        {"camera_id": "still", "kind": "images", "items": [{"bays": {"A": "free"}}]},
    )
    with pytest.raises(ValueError) as excinfo:
        run_evaluation(setup["config"], "still", bad)
    assert "image" in str(excinfo.value).lower()


def test_unknown_kind_is_rejected(setup):
    labels_path = dump(
        setup["labels_dir"] / "kind.json",
        {"camera_id": "vid", "kind": "stream", "frames": []},
    )
    with pytest.raises(ValueError) as excinfo:
        run_evaluation(setup["config"], "vid", labels_path)
    assert "Unknown label kind" in str(excinfo.value)

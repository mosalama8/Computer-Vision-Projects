"""Label-template helper tests (frames, contact sheet, YAML config, CLI)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest
from conftest import make_camera, write_app_config

from parksense.cli import main as cli_main
from parksense.labeling import make_label_template


def make_config(tmp_path: Path, media) -> Path:
    config_path = tmp_path / "configs" / "cameras.yaml"
    cameras = [
        make_camera("vid", path=str(media["clip"]), baseline_path=str(media["baseline"])),
        make_camera(
            "still",
            source_type="image",
            path=str(media["still_occupied"]),
            baseline_path=str(media["baseline"]),
        ),
    ]
    write_app_config(config_path, cameras, default_camera="vid")
    return config_path


def test_video_template_writes_frames_sheet_and_unlabeled_json(tmp_path, media):
    config_path = make_config(tmp_path, media)
    out = tmp_path / "template"
    result = make_label_template(config_path, "vid", count=4, out_dir=out, verbose=False)

    labels_path = out / "labels.json"
    assert labels_path.exists()
    assert result["labels_path"] == str(labels_path.resolve())
    assert result["sampled"] == 4
    assert result["bays"] == ["A", "B"]
    assert result["out_dir"] == str(out.resolve())
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    assert labels["camera_id"] == "vid" and labels["kind"] == "video"
    assert len(labels["frames"]) == 4
    indices = [frame["frame_index"] for frame in labels["frames"]]
    assert len(set(indices)) == 4 and indices == sorted(indices)
    assert all(0 <= index < 48 for index in indices)
    for frame in labels["frames"]:
        assert set(frame["bays"]) == {"A", "B"}
        assert set(frame["bays"].values()) == {"unlabeled"}
        # Each entry points at an extracted guide frame relative to labels.json.
        image_path = out / frame["image"]
        assert image_path.exists()
        image = cv2.imread(str(image_path))
        assert image is not None and image.shape == (180, 320, 3)
        assert frame["timestamp_seconds"] == pytest.approx(frame["frame_index"] / 12.0, abs=0.01)
    sheet = out / "contact_sheet.jpg"
    assert sheet.exists() and cv2.imread(str(sheet)) is not None
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "unlabeled" in readme and "occupied" in readme and "free" in readme
    assert "no detector predictions are shown" in readme.lower()
    # The helper never writes predictions into the labels file: only the schema
    # keys and "unlabeled" bay values are emitted.
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    assert set(payload) == {"camera_id", "kind", "notes", "frames"}
    for frame in payload["frames"]:
        assert set(frame) == {"frame_index", "timestamp_seconds", "image", "bays"}
        assert set(frame["bays"].values()) == {"unlabeled"}


def test_template_count_is_clamped_to_available_frames(tmp_path, media):
    config_path = make_config(tmp_path, media)
    out = tmp_path / "template-all"
    make_label_template(config_path, "vid", count=500, out_dir=out, verbose=False)
    labels = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert len(labels["frames"]) == 48
    assert [f["frame_index"] for f in labels["frames"]] == list(range(48))
    assert len(list((out / "frames").glob("*.jpg"))) == 48


def test_still_template_lists_bays_and_keeps_existing_image_reference(tmp_path, media):
    config_path = make_config(tmp_path, media)
    out = tmp_path / "still-template"
    make_label_template(config_path, "still", out_dir=out, verbose=False)
    labels = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert labels["camera_id"] == "still" and labels["kind"] == "images"
    assert len(labels["items"]) == 1
    item = labels["items"][0]
    assert item["bays"] == {"A": "unlabeled", "B": "unlabeled"}
    # The image reference resolves relative to the labels directory.
    assert (out / item["image"]).exists()
    assert item["source_image"].endswith("still_occupied.png")
    assert (out / "contact_sheet.jpg").exists()


def test_template_rejects_unknown_camera_and_camera_without_bays(tmp_path, media):
    config_path = make_config(tmp_path, media)
    with pytest.raises(ValueError) as excinfo:
        make_label_template(config_path, "ghost", out_dir=tmp_path / "x", verbose=False)
    assert "ghost" in str(excinfo.value)

    no_bays = tmp_path / "nobays" / "cameras.yaml"
    no_bays.parent.mkdir()
    write_app_config(
        no_bays, [make_camera("empty", path=str(media["clip"]), bays=[])], default_camera="empty"
    )
    with pytest.raises(ValueError) as excinfo:
        make_label_template(no_bays, "empty", out_dir=tmp_path / "y", verbose=False)
    assert "bay" in str(excinfo.value).lower()


def test_template_keeps_unrelated_files_in_output_directory(tmp_path, media):
    config_path = make_config(tmp_path, media)
    out = tmp_path / "existing-dir"
    out.mkdir()
    (out / "keep.txt").write_text("user file", encoding="utf-8")
    make_label_template(config_path, "vid", count=2, out_dir=out, verbose=False)
    assert (out / "keep.txt").read_text(encoding="utf-8") == "user file"
    labels = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert len(labels["frames"]) == 2


def test_cli_label_template_command(tmp_path, media):
    config_path = make_config(tmp_path, media)
    out = tmp_path / "cli-template"
    code = cli_main(
        [
            "label-template",
            "--config",
            str(config_path),
            "--camera",
            "vid",
            "--count",
            "3",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    labels = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert len(labels["frames"]) == 3

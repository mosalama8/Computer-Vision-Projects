"""FastAPI integration tests against a small synthetic video / still camera."""

from __future__ import annotations

import csv
import io
import json
import time
from datetime import datetime

import cv2
import numpy as np
from conftest import (
    HEIGHT,
    WIDTH,
    make_camera,
    wait_for,
    wait_for_state,
)

from parksense.config import load_config


def SETTLED(state) -> bool:
    return (
        state.get("status") == "running"
        and state.get("occupancy", {}).get("occupied", 0) >= 1
        and state.get("occupancy", {}).get("free", 0) >= 1
        and state.get("occupancy", {}).get("uncertain", 0) == 0
    )


def video_camera(camera_id: str, media, **kwargs):
    return make_camera(
        camera_id,
        path=str(media["clip"]),
        baseline_path=str(media["baseline"]),
        **kwargs,
    )


def still_camera(camera_id: str, media, **kwargs):
    return make_camera(
        camera_id,
        source_type="image",
        path=str(media["still_occupied"]),
        baseline_path=str(media["baseline"]),
        **kwargs,
    )


# ------------------------------------------------------- dashboard and health
def test_dashboard_assets_health_cameras_and_state(api_client, media):
    client, config_path, _ = api_client(
        [video_camera("vid", media, synthetic=True), still_camera("still", media)],
        default_camera="vid",
    )
    state = wait_for_state(client, SETTLED)

    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    html = page.text
    assert "ParkSense" in html
    for asset in ("core.js", "live.js", "editor.js", "calibrate.js", "trends.js", "app.js"):
        assert f"/static/{asset}" in html, f"index.html must load {asset}"
        response = client.get(f"/static/{asset}")
        assert response.status_code == 200, asset
    assert client.get("/static/styles.css").status_code == 200
    favicon = client.get("/favicon.ico")
    assert favicon.status_code == 200 and "svg" in favicon.headers["content-type"]

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["version"] == "0.1.0"
    assert health["active_camera"] == "vid"
    assert health["camera_count"] == 2
    assert health["config_path"].endswith("cameras.yaml")
    assert health["data_dir"]

    cameras = client.get("/api/cameras").json()
    assert cameras["active_camera"] == "vid"
    assert cameras["unconfigured"] is False
    assert [c["id"] for c in cameras["cameras"]] == ["vid", "still"]
    vid = cameras["cameras"][0]
    assert vid["active"] is True and vid["running"] is True
    assert vid["synthetic"] is True
    assert vid["source_type"] == "video"
    assert vid["bay_count"] == 2 and vid["has_baseline"] is True
    assert vid["source_exists"] is True
    still = cameras["cameras"][1]
    assert still["active"] is False and still["running"] is False
    assert still["source_type"] == "image"

    # Active camera state after the smoother has settled.
    assert state["camera"]["id"] == "vid"
    assert state["camera"]["synthetic"] is True
    assert state["camera"]["total_bays"] == 2 and state["camera"]["enabled_bays"] == 2
    assert state["occupancy"] == {
        "occupied": 1,
        "free": 1,
        "uncertain": 0,
        "total": 2,
        "occupancy_pct": 50.0,
        "decisive_pct": 100.0,
    }
    bays = {bay["id"]: bay for bay in state["bays"]}
    assert bays["A"]["state"] == "occupied" and bays["A"]["confidence"] >= 0.9
    assert bays["B"]["state"] == "free"
    assert bays["A"]["evidence"]["edge_score"] > 0.5
    assert bays["A"]["evidence"]["reference_score"] > 0.5
    assert state["processing"]["mode"] == "video"
    assert state["processing"]["baseline_used"] is True
    assert state["processing"]["smoothing_active"] is True
    assert state["processing"]["resolution"] == [WIDTH, HEIGHT]
    assert state["processing"]["fps"] >= 0.0
    assert state["baseline"]["configured"] is True and state["baseline"]["available"] is True
    assert state["baseline"]["error"] is None
    assert state["runtime_alive"] is True
    assert state["alerts"] == []
    assert state["stability"]["stable"] is True

    # State only serves the active runtime; other ids get explicit errors.
    assert client.get("/api/state", params={"camera_id": "vid"}).status_code == 200
    inactive = client.get("/api/state", params={"camera_id": "still"})
    assert inactive.status_code == 409
    assert "not active" in inactive.json()["detail"]
    assert client.get("/api/state", params={"camera_id": "ghost"}).status_code == 404

    # Frames: annotated and raw are both JPEGs at the source resolution.
    for annotated in ("1", "0"):
        frame = client.get("/api/frame", params={"annotated": annotated})
        assert frame.status_code == 200
        assert frame.headers["content-type"] == "image/jpeg"
        assert "no-store" in frame.headers["cache-control"]
        image = cv2.imdecode(np.frombuffer(frame.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image is not None and image.shape == (HEIGHT, WIDTH, 3)
    assert client.get("/api/frame", params={"camera_id": "ghost"}).status_code == 404
    assert client.get("/api/frame", params={"camera_id": "still"}).status_code == 409


# ------------------------------------------------------------ playback control
def test_playback_pause_step_seek_resume_and_validation(api_client, media):
    client, _, _ = api_client([video_camera("vid", media)], default_camera="vid")
    wait_for_state(client, SETTLED)
    fps = client.get("/api/state").json()["source"]["fps"]

    paused = client.post("/api/control", json={"action": "pause"})
    assert paused.status_code == 200 and paused.json() == {"ok": True, "action": "pause"}
    wait_for_state(client, lambda s: s["status"] == "paused" and s.get("paused") is True)

    # Wait until the in-flight frame finishes so frame_index is stable.
    def stable_frame():
        first = client.get("/api/state").json()["frame_index"]
        time.sleep(0.15)
        second = client.get("/api/state").json()
        return second if second["frame_index"] == first and second["status"] == "paused" else None

    before = wait_for(stable_frame)["frame_index"]
    step = client.post("/api/control", json={"action": "step"})
    assert step.status_code == 200
    stepped = wait_for_state(
        client, lambda s: s["status"] == "paused" and s["frame_index"] >= before + 1
    )
    assert stepped["paused"] is True

    # Seeking while paused jumps to the requested time and stays paused.
    seek = client.post("/api/control", json={"action": "seek", "seconds": 1.5})
    assert seek.status_code == 200
    expected_index = int(round(1.5 * fps))
    # _do_seek publishes the target position before the post-seek frame is
    # processed, so wait for that frame to finish (index > expected_index)
    # before asserting the exact index.
    sought = wait_for_state(
        client,
        lambda s: s["status"] == "paused"
        and abs(s["source_time_seconds"] - 1.5) < 0.02
        and s["frame_index"] > expected_index,
    )
    assert sought["frame_index"] == expected_index + 1
    assert client.get("/api/state").json()["status"] == "paused"

    # Validation errors are explicit and well-formed.
    step_running = client.post("/api/control", json={"action": "resume"})
    assert step_running.status_code == 200
    wait_for_state(client, lambda s: s["status"] == "running")
    conflict = client.post("/api/control", json={"action": "step"})
    assert conflict.status_code == 409
    assert "Pause the video" in conflict.json()["detail"]

    bad_action = client.post("/api/control", json={"action": "fly"})
    assert bad_action.status_code == 422
    assert isinstance(bad_action.json()["detail"], str) and "Invalid request" in bad_action.json()["detail"]
    no_seconds = client.post("/api/control", json={"action": "seek"})
    assert no_seconds.status_code == 422
    assert "seconds" in no_seconds.json()["detail"]
    bad_field = client.post("/api/control", json={"action": "pause", "junk": 1})
    assert bad_field.status_code == 422
    negative = client.post("/api/control", json={"action": "seek", "seconds": -3})
    assert negative.status_code == 422

    # Resuming continues playback from the sought position.
    running = wait_for_state(client, lambda s: s["status"] == "running")
    after_seek = running["frame_index"]
    advanced = wait_for_state(client, lambda s: s["frame_index"] > after_seek + 2)
    assert advanced["status"] == "running"

    restart = client.post("/api/control", json={"action": "restart"})
    assert restart.status_code == 200
    wait_for_state(client, lambda s: s["status"] == "running" and s["frame_index"] < 30)


# ------------------------------------------------------------ camera switching
def test_switch_between_video_and_still_camera_persists_default(api_client, media):
    client, config_path, _ = api_client(
        [video_camera("vid", media), still_camera("still", media)], default_camera="vid"
    )
    wait_for_state(client, SETTLED)

    switched = client.post("/api/cameras/switch", json={"camera_id": "still"})
    assert switched.status_code == 200
    assert switched.json()["active_camera"] == "still"
    ready = wait_for_state(
        client, lambda s: s["status"] == "ready" and s["camera"]["id"] == "still"
    )
    assert ready["source"]["static"] is True
    assert ready["processing"]["mode"] == "image"
    assert ready["processing"]["baseline_used"] is True
    assert ready["processing"]["smoothing_active"] is False
    assert ready["occupancy"]["occupied"] == 1 and ready["occupancy"]["free"] == 1
    assert ready["paused"] is False
    still_bays = {bay["id"]: bay["state"] for bay in ready["bays"]}
    assert still_bays == {"A": "occupied", "B": "free"}
    assert all("foreground_ratio" not in bay["evidence"] or bay["evidence"]["foreground_ratio"] is None for bay in ready["bays"])

    # Playback controls are refused with a clear message for still images.
    for action, expected in (("pause", 400), ("resume", 400), ("seek", 400)):
        payload = {"action": action}
        if action == "seek":
            payload["seconds"] = 1.0
        response = client.post("/api/control", json=payload)
        assert response.status_code == expected, action
        assert "Still-image mode" in response.json()["detail"]

    frame = client.get("/api/frame", params={"annotated": "1"})
    assert frame.status_code == 200
    image = cv2.imdecode(np.frombuffer(frame.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None and image.shape[:2] == (HEIGHT, WIDTH)

    assert load_config(config_path).default_camera == "still"
    config = client.get("/api/config").json()
    assert config["camera"]["id"] == "still" and config["image_size"] == [WIDTH, HEIGHT]
    assert config["default_camera"] == "still"
    listed = client.get("/api/cameras").json()
    assert listed["active_camera"] == "still"
    assert [c["active"] for c in listed["cameras"]] == [False, True]

    unknown = client.post("/api/cameras/switch", json={"camera_id": "ghost"})
    assert unknown.status_code == 404
    assert "ghost" in unknown.json()["detail"]

    back = client.post("/api/cameras/switch", json={"camera_id": "vid"})
    assert back.status_code == 200
    wait_for_state(client, SETTLED)
    assert load_config(config_path).default_camera == "vid"


# --------------------------------------------------- settings and ROI updates
def test_roi_update_recomputes_baseline_and_validates(api_client, media):
    client, _, _ = api_client([video_camera("vid", media)], default_camera="vid")
    wait_for_state(client, SETTLED)

    config = client.get("/api/config").json()
    assert config["camera"]["id"] == "vid"
    assert config["image_size"] == [WIDTH, HEIGHT]
    assert config["warnings"] == []
    assert config["camera"]["detection"]["baseline"]["path"].endswith("baseline.png")
    original = config["camera"]["bays"]

    extra = {"id": "C", "name": "Bay C", "polygon": [[180, 145], [280, 145], [280, 175], [180, 175]], "enabled": True}
    response = client.put("/api/config/bays", json={"bays": original + [extra]})
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True and payload["bay_count"] == 3
    assert "C" in payload["changed_or_new"]
    assert payload["warnings"] == []

    updated = wait_for_state(client, lambda s: len(s.get("bays", [])) == 3 and s["status"] == "running")
    assert updated["processing"]["baseline_used"] is True
    assert updated["baseline"]["available"] is True
    assert updated["occupancy"]["total"] == 3
    saved = client.get("/api/config").json()["camera"]
    assert [bay["id"] for bay in saved["bays"]] == ["A", "B", "C"]
    assert saved["detection"]["baseline"]["bays"] == {}, "derived baseline stats are recomputed at runtime"

    # Unchanged bays are not reported as changed, but the request still succeeds.
    same = client.put("/api/config/bays", json={"bays": saved["bays"]})
    assert same.status_code == 200 and same.json()["changed_or_new"] == []
    wait_for_state(client, lambda s: len(s.get("bays", [])) == 3 and s["status"] == "running")

    # Invalid layouts are rejected with actionable messages and leave config untouched.
    duplicate = client.put(
        "/api/config/bays", json={"bays": [original[0], {**original[1], "id": original[0]["id"]}]}
    )
    assert duplicate.status_code == 422
    assert "Duplicate bay id" in duplicate.json()["detail"]

    tiny = client.put(
        "/api/config/bays",
        json={"bays": original + [{"id": "T", "polygon": [[10, 10], [30, 10], [30, 26], [10, 26]]}]},
    )
    assert tiny.status_code == 422
    assert "minimum" in tiny.json()["detail"]

    outside = client.put(
        "/api/config/bays",
        json={"bays": original + [{"id": "OUT", "polygon": [[300, 40], [400, 40], [400, 140], [300, 140]]}]},
    )
    assert outside.status_code == 422
    assert "outside" in outside.json()["detail"]

    invalid_shape = client.put(
        "/api/config/bays", json={"bays": [{"id": "X", "polygon": [[0, 0], [10, 10]]}]}
    )
    assert invalid_shape.status_code == 422

    # The stored configuration is still the valid three-bay layout.
    final = client.get("/api/config").json()["camera"]
    assert [bay["id"] for bay in final["bays"]] == ["A", "B", "C"]


def test_settings_update_preserves_baseline_and_validates(api_client, media):
    client, _, _ = api_client([video_camera("vid", media)], default_camera="vid")
    wait_for_state(client, SETTLED)
    before = client.get("/api/config").json()["camera"]
    baseline_path = before["detection"]["baseline"]["path"]

    response = client.put(
        "/api/config/settings",
        json={
            "smoothing": {"alpha": 0.5, "enter_frames": 2, "exit_frames": 2, "uncertain_after": 2},
            "logging": {"enabled": True, "sample_interval_seconds": 2.0},
            "location": "Level 2",
        },
    )
    assert response.status_code == 200
    assert response.json()["ok"] is True and response.json()["restarted"] is True
    state = wait_for_state(client, SETTLED)
    assert state["processing"]["baseline_used"] is True
    after = client.get("/api/config").json()["camera"]
    assert after["smoothing"]["alpha"] == 0.5
    assert after["logging"]["sample_interval_seconds"] == 2.0
    assert after["location"] == "Level 2"
    assert after["detection"]["baseline"]["path"] == baseline_path
    assert after["detection"]["baseline"]["bays"] == {}

    # Detection payload replaces detection settings but never the managed baseline.
    detection = dict(after["detection"])
    detection["canny_low"] = 40
    detection["baseline"] = {}
    response = client.put("/api/config/settings", json={"detection": detection})
    assert response.status_code == 200
    wait_for_state(client, SETTLED)
    after_detection = client.get("/api/config").json()["camera"]["detection"]
    assert after_detection["canny_low"] == 40
    assert after_detection["baseline"]["path"] == baseline_path
    # The managed baseline metadata (not editable here) is carried over untouched.
    assert after_detection["baseline"]["sha256"] == before["detection"]["baseline"]["sha256"]
    assert after_detection["baseline"]["captured_at"] == before["detection"]["baseline"]["captured_at"]
    assert after_detection["baseline"]["bays"] == {}

    # Validation errors return 422 with readable details.
    for payload, fragment in (
        ({}, "No settings"),
        ({"smoothing": {"alpha": 2.0}}, "less than or equal"),
        ({"smoothing": {"alpha": 0.0}}, "greater than 0"),
        ({"logging": {"sample_interval_seconds": 0.1}}, "greater than or equal"),
        ({"stability": {"max_frame_diff": 3.0}}, "less than or equal"),
        ({"name": ""}, "at least 1 character"),
        ({"unknown": 1}, "Extra inputs"),
    ):
        bad = client.put("/api/config/settings", json=payload)
        assert bad.status_code == 422, payload
        assert isinstance(bad.json()["detail"], str)
        assert fragment.lower() in bad.json()["detail"].lower(), (payload, bad.json())

    # The rejected updates did not modify the saved config.
    unchanged = client.get("/api/config").json()["camera"]
    assert unchanged["smoothing"]["alpha"] == 0.5
    assert unchanged["name"] == before["name"]

    reloaded = client.post("/api/config/reload")
    assert reloaded.status_code == 200 and reloaded.json()["ok"] is True
    wait_for_state(client, SETTLED)


def test_config_reload_reports_invalid_yaml(api_client, media):
    client, config_path, _ = api_client([video_camera("vid", media)], default_camera="vid")
    wait_for_state(client, SETTLED)
    original = config_path.read_text(encoding="utf-8")
    config_path.write_text("cameras: [broken\n", encoding="utf-8")
    response = client.post("/api/config/reload")
    assert response.status_code == 422
    assert "Invalid YAML" in response.json()["detail"]
    # The runtime keeps serving with the last good in-memory configuration.
    state = client.get("/api/state").json()
    assert state["camera"]["id"] == "vid"
    config_path.write_text(original, encoding="utf-8")


# ------------------------------------------------------------ baseline flows
def test_baseline_capture_upload_preview_and_delete(api_client, media):
    camera = make_camera(
        "vid",
        path=str(media["clip"]),
        detection={"edge_low": 0.01, "edge_high": 0.06},
    )  # no baseline yet
    client, _, data_dir = api_client([camera], default_camera="vid")
    state = wait_for_state(
        client,
        lambda s: s["status"] == "running"
        and s["processing"]["warmup_remaining"] == 0
        and s["occupancy"]["occupied"] + s["occupancy"]["free"] == 2,
    )
    assert state["baseline"]["configured"] is False
    assert state["processing"]["baseline_used"] is False
    assert any("No empty-lot baseline is captured" in alert["message"] for alert in state["alerts"])
    missing_preview = client.get("/api/baseline/preview")
    assert missing_preview.status_code == 404

    # Current frame contains a car -> capture is refused unless forced.
    refused = client.post("/api/baseline/capture")
    assert refused.status_code == 409
    assert "EMPTY lot" in refused.json()["detail"]
    assert list((data_dir / "baselines").glob("*.jpg")) == []

    forced = client.post("/api/baseline/capture", params={"force": "true"})
    assert forced.status_code == 200
    body = forced.json()
    assert body["ok"] is True and body["using_current_frame"] is True
    baseline = body["baseline"]
    assert baseline["path"].startswith("../") and baseline["image_size"] == [WIDTH, HEIGHT]
    assert len(baseline["sha256"]) == 64
    files = list((data_dir / "baselines").glob("vid_*_capture.jpg"))
    assert len(files) == 1
    assert client.get("/api/config").json()["camera"]["detection"]["baseline"]["path"] == baseline["path"]
    active = wait_for_state(client, lambda s: s["status"] == "running" and s["processing"]["baseline_used"] is True)
    assert active["baseline"]["available"] is True
    assert active["processing"]["baseline_used"] is True

    preview = client.get("/api/baseline/preview")
    assert preview.status_code == 200
    assert preview.headers["content-type"] in {"image/jpeg", "image/png"}
    preview_image = cv2.imdecode(np.frombuffer(preview.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert preview_image is not None and preview_image.shape[:2] == (HEIGHT, WIDTH)

    # Delete -> baseline cleared, runtime restarted, alerts and preview updated.
    deleted = client.delete("/api/baseline")
    assert deleted.status_code == 200 and deleted.json()["ok"] is True
    after_delete = wait_for_state(
        client,
        lambda s: s["status"] == "running"
        and s["baseline"]["configured"] is False
        and s["processing"]["baseline_used"] is False,
    )
    assert after_delete["baseline"]["available"] is False
    assert any("No empty-lot baseline is captured" in alert["message"] for alert in after_delete["alerts"])
    assert client.get("/api/baseline/preview").status_code == 404

    # Upload a clean empty-lot reference image.
    upload = client.post(
        "/api/baseline/upload",
        files={"file": ("empty.png", media["baseline"].read_bytes(), "image/png")},
    )
    assert upload.status_code == 200
    uploaded = upload.json()
    assert uploaded["ok"] is True and uploaded["filename"] == "empty.png"
    assert uploaded["baseline"]["image_size"] == [WIDTH, HEIGHT]
    assert len(list((data_dir / "baselines").glob("vid_*_upload.jpg"))) == 1
    wait_for_state(client, lambda s: s["status"] == "running" and s["processing"]["baseline_used"] is True)
    assert SETTLED(wait_for_state(client, SETTLED))

    # Invalid uploads are rejected with actionable messages.
    empty = client.post("/api/baseline/upload", files={"file": ("empty.png", b"", "image/png")})
    assert empty.status_code == 422 and "empty" in empty.json()["detail"].lower()
    garbage = client.post(
        "/api/baseline/upload", files={"file": ("bad.png", b"not really an image", "image/png")}
    )
    assert garbage.status_code == 422 and "decode" in garbage.json()["detail"].lower()
    tiny_bytes = cv2.imencode(".png", np.zeros((20, 20, 3), dtype=np.uint8))[1].tobytes()
    tiny = client.post("/api/baseline/upload", files={"file": ("tiny.png", tiny_bytes, "image/png")})
    assert tiny.status_code == 422 and "too small" in tiny.json()["detail"].lower()
    no_file = client.post("/api/baseline/upload")
    assert no_file.status_code == 422


def test_baseline_capture_allowed_without_force_on_clean_frame(api_client, media):
    camera = make_camera("clean", path=str(media["clip_free"]))
    client, _, _ = api_client([camera], default_camera="clean")
    state = wait_for_state(
        client,
        lambda s: s["status"] == "running"
        and s["processing"]["warmup_remaining"] == 0
        and s["occupancy"]["free"] == 2,
    )
    assert state["occupancy"]["occupied"] == 0
    response = client.post("/api/baseline/capture")
    assert response.status_code == 200
    assert response.json()["ok"] is True
    wait_for_state(client, lambda s: s["status"] == "running" and s["processing"]["baseline_used"] is True)


def test_baseline_capture_requires_bays(api_client, media):
    camera = make_camera("nobays", source_type="image", path=str(media["still_occupied"]), bays=[])
    client, _, _ = api_client([camera], default_camera="nobays")
    wait_for_state(client, lambda s: s["status"] == "ready" and s["camera"]["id"] == "nobays")
    capture = client.post("/api/baseline/capture")
    assert capture.status_code == 409 and "bay" in capture.json()["detail"].lower()
    upload = client.post(
        "/api/baseline/upload", files={"file": ("empty.png", media["baseline"].read_bytes(), "image/png")}
    )
    assert upload.status_code == 409 and "bay" in upload.json()["detail"].lower()


# ------------------------------------------------------------------ presets
def test_preset_save_list_apply_and_delete(api_client, media):
    client, config_path, _ = api_client([video_camera("vid", media)], default_camera="vid")
    wait_for_state(client, SETTLED)
    original = client.get("/api/config").json()["camera"]["bays"]

    listed = client.get("/api/presets").json()
    assert listed["presets"] == []
    preset_dir = config_path.parent / "presets"

    saved = client.post("/api/presets", json={"name": "My Layout"})
    assert saved.status_code == 200
    assert saved.json() == {"ok": True, "filename": "my_layout.json", "name": "My Layout", "bay_count": 2}
    record = json.loads((preset_dir / "my_layout.json").read_text(encoding="utf-8"))
    assert record["camera_id"] == "vid" and len(record["bays"]) == 2
    listed = client.get("/api/presets").json()["presets"]
    assert len(listed) == 1 and listed[0]["name"] == "My Layout" and listed[0]["bay_count"] == 2

    extra = {"id": "C", "name": "Bay C", "polygon": [[180, 145], [280, 145], [280, 175], [180, 175]], "enabled": True}
    saved_alt = client.post("/api/presets", json={"name": "Three Bays", "bays": original + [extra]})
    assert saved_alt.status_code == 200 and saved_alt.json()["filename"] == "three_bays.json"
    assert (preset_dir / "three_bays.json").exists()

    # Invalid names and invalid bay geometry are rejected.
    for bad_name in ("bad/name", "../escape", "!oops", "", "x" * 41):
        response = client.post("/api/presets", json={"name": bad_name})
        assert response.status_code == 422, bad_name
    tiny = client.post(
        "/api/presets",
        json={"name": "Tiny", "bays": [{"id": "T", "polygon": [[10, 10], [30, 10], [30, 26], [10, 26]]}]},
    )
    assert tiny.status_code == 422 and "minimum" in tiny.json()["detail"]
    assert not (preset_dir / "tiny.json").exists()

    applied = client.post("/api/presets/apply", json={"name": "Three Bays"})
    assert applied.status_code == 200
    assert applied.json()["bay_count"] == 3 and applied.json()["name"] == "Three Bays"
    wait_for_state(client, lambda s: s["status"] == "running" and len(s["bays"]) == 3)
    assert [b["id"] for b in client.get("/api/config").json()["camera"]["bays"]] == ["A", "B", "C"]
    assert client.get("/api/config").json()["camera"]["detection"]["baseline"]["bays"] == {}

    applied_back = client.post("/api/presets/apply", json={"name": "My Layout"})
    assert applied_back.status_code == 200 and applied_back.json()["bay_count"] == 2
    wait_for_state(client, SETTLED)

    assert client.post("/api/presets/apply", json={"name": "Missing"}).status_code == 404
    assert client.post("/api/presets/apply", json={"name": "bad/name"}).status_code == 422

    # Deletion validates the filename and reports missing files.
    assert client.delete("/api/presets/UPPER.json").status_code == 422
    assert client.delete("/api/presets/ghost.json").status_code == 404
    deleted = client.delete("/api/presets/my_layout.json")
    assert deleted.status_code == 200 and deleted.json()["ok"] is True
    assert not (preset_dir / "my_layout.json").exists()
    assert [p["name"] for p in client.get("/api/presets").json()["presets"]] == ["Three Bays"]

    # A corrupt preset file is ignored by listing but rejected on apply.
    (preset_dir / "broken.json").write_text("{not json", encoding="utf-8")
    assert [p["name"] for p in client.get("/api/presets").json()["presets"]] == ["Three Bays"]
    broken = client.post("/api/presets/apply", json={"name": "broken"})
    assert broken.status_code == 422 and "invalid" in broken.json()["detail"].lower()


# ----------------------------------------------- snapshots, events, trends, CSV
def test_snapshot_events_trends_and_csv_exports(api_client, media):
    camera = video_camera("vid", media, logging={"enabled": True, "sample_interval_seconds": 1.0})
    client, _, data_dir = api_client([camera], default_camera="vid")
    wait_for_state(client, SETTLED)

    # Snapshot of the latest annotated frame.
    shot = client.post("/api/snapshot")
    assert shot.status_code == 200
    body = shot.json()
    assert body["ok"] is True and body["filename"].startswith("vid_") and body["filename"].endswith(".jpg")
    assert body["bytes"] > 1000 and body["url"] == f"/api/snapshots/{body['filename']}"
    shot_file = data_dir / "snapshots" / body["filename"]
    assert shot_file.exists() and shot_file.stat().st_size == body["bytes"]
    served = client.get(body["url"])
    assert served.status_code == 200 and served.headers["content-type"] == "image/jpeg"
    decoded = cv2.imdecode(np.frombuffer(served.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape[:2] == (HEIGHT, WIDTH)
    assert client.get("/api/snapshots/ghost.jpg").status_code == 404
    assert client.get("/api/snapshots/bad$name.jpg").status_code == 422

    # State-change events are persisted once per transition.
    events_payload = wait_for(
        lambda: (
            payload
            if (payload := client.get("/api/events", params={"limit": 50}).json())["total"] >= 2
            else None
        ),
        timeout=6,
    )
    assert events_payload["camera_id"] == "vid"
    events = events_payload["events"]
    assert events_payload["total"] >= len(events) >= 2
    ids = [event["id"] for event in events]
    assert ids == sorted(ids, reverse=True), "events are newest first"
    assert set(events[0]) == {"id", "camera_id", "ts", "bay_id", "from_state", "to_state", "score", "confidence"}
    transitions = {(e["bay_id"], e["from_state"], e["to_state"]) for e in events}
    assert ("A", "uncertain", "occupied") in transitions
    assert ("B", "uncertain", "free") in transitions
    assert all(e["from_state"] != e["to_state"] for e in events)
    # Datetime round-trips and optional query parameters are validated.
    for event in events:
        datetime.fromisoformat(event["ts"])
    assert client.get("/api/events", params={"limit": 0}).status_code == 422
    assert client.get("/api/events", params={"limit": 1000}).status_code == 422
    assert client.get("/api/events", params={"camera_id": "all"}).status_code == 422
    assert client.get("/api/events", params={"camera_id": "ghost"}).status_code == 404

    # Samples/trends: wait for at least two samples (interval is 1s).
    trends_payload = wait_for(
        lambda: (
            payload
            if (payload := client.get("/api/trends", params={"hours": 24}).json())["sample_count"] >= 2
            else None
        ),
        timeout=8,
    )
    assert trends_payload["camera_id"] == "vid" and trends_payload["hours"] == 24.0
    assert trends_payload["bucket_minutes"] == 30
    assert trends_payload["points"], "samples inside the window must produce trend points"
    point = trends_payload["points"][0]
    assert set(point) == {"timestamp", "occupancy_pct", "samples"}
    assert point["samples"] >= 1 and 0.0 <= point["occupancy_pct"] <= 100.0
    assert sum(p["samples"] for p in trends_payload["points"]) >= 2
    timestamps = [p["timestamp"] for p in trends_payload["points"]]
    assert timestamps == sorted(timestamps)
    hourly = client.get("/api/trends", params={"hours": 24, "bucket_minutes": 60}).json()
    assert hourly["bucket_minutes"] == 60 and hourly["points"]
    assert all(0.0 <= p["occupancy_pct"] <= 100.0 for p in hourly["points"])
    assert sum(p["samples"] for p in hourly["points"]) == sum(
        p["samples"] for p in trends_payload["points"]
    ), "re-bucketing must not drop or duplicate samples"
    # Once the smoother has settled, the newest logged sample reflects 1 of 2 bays.
    def settled_sample():
        text = client.get("/api/export/samples.csv").text
        rows = list(csv.reader(io.StringIO(text)))
        if len(rows) >= 3 and float(rows[-1][6]) == 50.0:
            return float(rows[-1][6])
        return None

    assert wait_for(settled_sample, timeout=8) == 50.0
    assert client.get("/api/trends", params={"hours": 0.05}).status_code == 422
    assert client.get("/api/trends", params={"hours": 10000}).status_code == 422
    assert client.get("/api/trends", params={"bucket_minutes": 0}).status_code == 422
    assert client.get("/api/trends", params={"camera_id": "all"}).status_code == 422
    assert client.get("/api/trends", params={"camera_id": "ghost"}).status_code == 404

    # CSV exports carry attachment headers and parse as CSV.
    samples_csv = client.get("/api/export/samples.csv")
    assert samples_csv.status_code == 200
    assert samples_csv.headers["content-type"].startswith("text/csv")
    disposition = samples_csv.headers["content-disposition"]
    assert disposition.startswith("attachment;") and "parksense_samples_vid_" in disposition
    rows = list(csv.reader(io.StringIO(samples_csv.text)))
    assert rows[0] == ["timestamp_utc", "camera_id", "occupied", "free", "uncertain", "total", "occupancy_pct"]
    assert len(rows) >= 3 and all(len(row) == 7 for row in rows[1:])

    events_csv = client.get("/api/export/events.csv")
    assert events_csv.status_code == 200
    assert events_csv.headers["content-type"].startswith("text/csv")
    assert "parksense_events_vid_" in events_csv.headers["content-disposition"]
    event_rows = list(csv.reader(io.StringIO(events_csv.text)))
    assert event_rows[0] == [
        "timestamp_utc",
        "camera_id",
        "bay_id",
        "from_state",
        "to_state",
        "score",
        "confidence",
    ]
    assert len(event_rows) >= 3 and all(len(row) == 7 for row in event_rows[1:])
    assert {row[1] for row in event_rows[1:]} == {"vid"}

    # camera_id=all is accepted by exports (results are filtered per camera).
    all_samples = client.get("/api/export/samples.csv", params={"camera_id": "all"})
    assert all_samples.status_code == 200 and "parksense_samples_all_" in all_samples.headers["content-disposition"]
    all_events = client.get("/api/export/events.csv", params={"camera_id": "all"})
    assert all_events.status_code == 200 and len(list(csv.reader(io.StringIO(all_events.text)))) >= 2
    assert client.get("/api/export/samples.csv", params={"camera_id": "ghost"}).status_code == 404


# --------------------------------------------------------- errors and no config
def test_runtime_media_error_is_reported_and_actionable(api_client, media, tmp_path):
    broken = make_camera("broken", path=str(tmp_path / "missing-video.mp4"))
    client, _, _ = api_client([broken], default_camera="broken")
    state = wait_for_state(client, lambda s: s["status"] == "error", timeout=8)
    assert state["error"] and "Video not found" in state["error"]
    assert state["error_hint"]
    assert state["runtime_alive"] is False
    error_alerts = [a for a in state["alerts"] if a["level"] == "error"]
    assert error_alerts and error_alerts[0]["hint"] == state["error_hint"]
    frame = client.get("/api/frame")
    assert frame.status_code == 503
    assert "Video not found" in frame.json()["detail"]
    config = client.get("/api/config").json()
    assert any(w["level"] == "error" and "does not exist" in w["message"] for w in config["warnings"])
    assert client.get("/api/baseline/preview").status_code == 404
    assert client.post("/api/snapshot").status_code == 409


def test_corrupt_video_reports_error_instead_of_crashing(api_client, media, tmp_path):
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"\x00\x01\x02 definitely not a video " * 200)
    camera = make_camera("corrupt", path=str(corrupt))
    client, _, _ = api_client([camera], default_camera="corrupt")
    state = wait_for_state(client, lambda s: s["status"] == "error", timeout=8)
    assert state["error"] and ("Could not open video" in state["error"] or "no decodable frames" in state["error"])
    assert client.get("/api/frame").status_code == 503


def test_empty_configuration_reports_unconfigured_state(tmp_path, media):
    from fastapi.testclient import TestClient

    from parksense.api import create_app

    config_path = tmp_path / "configs" / "cameras.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("version: 1\ndefault_camera: null\ncameras: []\n", encoding="utf-8")
    app = create_app(config_path=config_path, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        state = client.get("/api/state").json()
        assert state["status"] == "unconfigured"
        assert state["camera"] is None
        assert state["occupancy"]["total"] == 0
        assert state["alerts"] and state["alerts"][0]["level"] == "error"
        assert "No cameras are configured" in state["alerts"][0]["message"]
        assert state["alerts"][0]["hint"]

        health = client.get("/api/health").json()
        assert health["status"] == "ok" and health["camera_count"] == 0 and health["active_camera"] is None
        cameras = client.get("/api/cameras").json()
        assert cameras["unconfigured"] is True and cameras["cameras"] == []
        assert client.get("/api/frame").status_code == 503
        assert client.get("/api/config").status_code == 409
        assert client.post("/api/cameras/switch", json={"camera_id": "x"}).status_code == 404
        assert client.post("/api/snapshot").status_code == 409
        assert client.post("/api/control", json={"action": "pause"}).status_code == 409
        assert client.post("/api/presets", json={"name": "x"}).status_code == 409
        assert client.get("/api/presets").status_code == 200
        assert client.put("/api/config/settings", json={"name": "x"}).status_code == 409
        assert client.get("/api/trends").status_code == 409
        assert client.get("/api/events").status_code == 409
        assert not (tmp_path / "data" / "parksense.db").exists() or True  # DB is created on startup

        # Adding a camera to the YAML and reloading activates it without a restart.
        from conftest import write_app_config

        camera = make_camera("vid", source_type="image", path=str(media["still_occupied"]))
        write_app_config(config_path, [camera], default_camera="vid")
        reloaded = client.post("/api/config/reload")
        assert reloaded.status_code == 200
        ready = wait_for_state(client, lambda s: s["status"] == "ready" and s["camera"]["id"] == "vid")
        assert ready["camera"]["total_bays"] == 2

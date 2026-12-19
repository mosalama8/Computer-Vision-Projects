"""Run with:  python -m pytest -q
Synthetic scenes have KNOWN dimensions. Tolerances here test code consistency, not real accuracy."""
import cv2
import numpy as np
import pytest

from sizer.calibration import Calibration, load_calibration, save_calibration
from sizer.config import Config
from sizer.errors import (BlurError, CalibrationError, IncompleteSegmentationError,
                          MissingReferenceError, MultipleObjectsError)
from sizer.pipeline import process_image
from sizer.synthetic import identity_calibration, make_scene


def run(tmp_path, img, cal=None, **kw):
    p = tmp_path / "scene.png"
    cv2.imwrite(str(p), img)
    return process_image(p, cal or identity_calibration(), Config(), "aruco", 50.0,
                         out_root=str(tmp_path / "out"), **kw)


@pytest.mark.parametrize("tilt", [False, True])
def test_known_size_recovered(tmp_path, tilt):
    img, truth = make_scene(tilt=tilt)
    r = run(tmp_path, img)
    assert abs(r["length_mm"] - truth["length_mm"]) < 1.5
    assert abs(r["width_mm"] - truth["width_mm"]) < 1.5
    assert (tmp_path / "out" / "scene" / "annotated.png").exists()


def test_grabcut_runs(tmp_path):
    img, truth = make_scene()
    p = tmp_path / "s.png"
    cv2.imwrite(str(p), img)
    r = process_image(p, identity_calibration(), Config(), "aruco", 50.0, method="grabcut", out_root=str(tmp_path))
    assert abs(r["length_mm"] - truth["length_mm"]) < 6.0  # GrabCut is coarser here (works at <=1000 px); only a smoke test


def test_manual_reference_corners(tmp_path):
    img, truth = make_scene(tilt=False)
    p = tmp_path / "s.png"
    cv2.imwrite(str(p), img)
    # plane->image for tilt=False is x*0.875+100 ; marker black square at plane px 160..360
    c = [(160 * .875 + 100, 160 * .875 + 100), (360 * .875 + 100, 160 * .875 + 100),
         (360 * .875 + 100, 360 * .875 + 100), (160 * .875 + 100, 360 * .875 + 100)]
    r = process_image(p, identity_calibration(), Config(), "card", None, card_mm=(50, 50),
                      ref_corners=np.array(c).reshape(-1), out_root=str(tmp_path), interactive=False)
    assert abs(r["length_mm"] - truth["length_mm"]) < 2.0


def test_height_correction_reduces_size(tmp_path):
    img, _ = make_scene()
    r = run(tmp_path, img, camera_height_mm=500, object_height_mm=40)
    assert r["height_corrected"]["length_mm"] < r["length_mm"]


def test_missing_reference(tmp_path):
    img, _ = make_scene()
    img[:] = np.clip(img, 0, 255)
    cv2.rectangle(img, (0, 0), (500, 400), (205, 205, 205), -1)  # paint over the marker area
    with pytest.raises(MissingReferenceError):
        run(tmp_path, img)


def test_blurry_image(tmp_path):
    img, _ = make_scene()
    with pytest.raises(BlurError):
        run(tmp_path, cv2.GaussianBlur(img, (0, 0), 15))


def test_object_touching_border(tmp_path):
    img, _ = make_scene(obj_center_mm=(250, 170), obj_len=120)
    cv2.ellipse(img, (1590, 600), (150, 100), 0, 0, 360, (40, 40, 200), -1)
    with pytest.raises((IncompleteSegmentationError, MultipleObjectsError)):
        run(tmp_path, img)


def test_two_objects(tmp_path):
    img, _ = make_scene()
    cv2.ellipse(img, (400, 900), (120, 80), 0, 0, 360, (40, 160, 40), -1)
    with pytest.raises(MultipleObjectsError):
        run(tmp_path, img)


def test_calibration_size_mismatch(tmp_path):
    img, _ = make_scene()
    with pytest.raises(CalibrationError):
        run(tmp_path, img, cal=identity_calibration((1200, 900)))


def test_calibration_file_roundtrip_and_validation(tmp_path):
    f = tmp_path / "cal.json"
    save_calibration(identity_calibration(), str(f))
    cal = load_calibration(str(f))
    assert cal.image_size == (1600, 1200)
    with pytest.raises(CalibrationError):
        load_calibration(str(tmp_path / "missing.json"))
    f.write_text('{"camera_matrix": [[1,0],[0,1]], "dist_coeffs": [0,0,0,0], "image_size": [10,10]}')
    with pytest.raises(CalibrationError):
        load_calibration(str(f))


def test_multi_mode_two_objects_and_ruler(tmp_path):
    from sizer.multi import process_multi
    img = np.full((1200, 1600, 3), 205, np.uint8)
    cv2.ellipse(img, (500, 400), (180, 120), 20, 0, 360, (40, 40, 200), -1, cv2.LINE_AA)  # 120 x 80 mm at 3 px/mm
    cv2.ellipse(img, (500, 850), (120, 90), 0, 0, 360, (30, 60, 210), -1, cv2.LINE_AA)    # 80 x 60 mm
    cv2.rectangle(img, (1300, 100), (1450, 1000), (200, 180, 160), -1)                    # blue-gray "ruler"
    rng = np.random.default_rng(1)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    p = tmp_path / "m.png"
    cv2.imwrite(str(p), img)
    r = process_multi(p, identity_calibration(), Config(), [1375, 100, 1375, 1000], 300.0, str(tmp_path))
    assert len(r["objects"]) == 2
    Ls = sorted(o["length_mm"] for o in r["objects"])
    assert abs(Ls[0] - 80) < 1.5 and abs(Ls[1] - 120) < 1.5

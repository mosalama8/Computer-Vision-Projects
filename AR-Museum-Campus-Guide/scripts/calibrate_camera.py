import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import cv2
import numpy as np
from app.common import load_json

def main():
    parser = argparse.ArgumentParser(description="Calibrate camera from checkerboard images.")
    parser.add_argument("--input", default="data/raw/calibration",
                        help="Folder containing checkerboard images")
    args = parser.parse_args()

    settings = load_json("config/settings.json")
    cols, rows = settings["checkerboard_inner_corners"]
    square = settings["checkerboard_square_size_mm"] / 1000.0
    pattern = (int(cols), int(rows))

    object_template = np.zeros((rows * cols, 3), np.float32)
    object_template[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    object_template *= square

    object_points, image_points = [], []
    image_size = None
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        paths.extend((ROOT / args.input).glob(ext))

    if not paths:
        raise SystemExit(f"No calibration images found in {ROOT / args.input}")

    for path in sorted(paths):
        image = cv2.imread(str(path))
        if image is None:
            print(f"Skipping unreadable image: {path.name}")
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(
            gray, pattern,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not found:
            print(f"Checkerboard not found: {path.name}")
            continue
        refined = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )
        object_points.append(object_template.copy())
        image_points.append(refined)
        print(f"Accepted: {path.name}")

    if len(object_points) < 10:
        raise SystemExit(
            f"Only {len(object_points)} usable images. Capture at least 10; 15-25 varied views are recommended."
        )

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )

    # Mean reprojection error across calibration images.
    errors = []
    for obj, observed, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
        errors.append(cv2.norm(observed, projected, cv2.NORM_L2) / len(projected))
    mean_error = float(np.mean(errors))

    output = ROOT / settings["calibration_file"]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, camera_matrix=camera_matrix,
             dist_coeffs=dist_coeffs, image_size=np.array(image_size))
    print(f"\nCalibration saved to: {output}")
    print(f"Image size: {image_size}")
    print(f"RMS calibration error: {rms:.4f}")
    print(f"Mean per-corner reprojection error: {mean_error:.4f} pixels")
    print("These are your measured calibration outputs; inspect and validate them independently.")

if __name__ == "__main__":
    main()

"""One-time camera calibration from chessboard photos.

Example:
  python calibrate.py --images data/calibration_images --cols 9 --rows 6 --square-mm 25.0
"""
import argparse
import sys

import cv2
import numpy as np

from sizer.calibration import calibrate_from_folder, save_calibration
from sizer.errors import SizerError


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="data/calibration_images")
    ap.add_argument("--cols", type=int, required=True, help="INNER corners along the long side (e.g. 9)")
    ap.add_argument("--rows", type=int, required=True, help="INNER corners along the short side (e.g. 6)")
    ap.add_argument("--square-mm", type=float, required=True, help="MEASURED printed square size in mm")
    ap.add_argument("--out", default="calibration/camera_calibration.json")
    ap.add_argument("--debug-dir", default="outputs/calibration_debug")
    ap.add_argument("--fix-k3", action="store_true", help="fix 3rd radial term (try if you have <15 images)")
    ap.add_argument("--normalize-orientation", action="store_true",
                    help="rotate portrait photos to landscape (use if your photos mix both; produce photos are handled automatically)")
    ap.add_argument("--min-images", type=int, default=10, help="minimum usable images (default 10)")
    a = ap.parse_args()
    try:
        cal, rep = calibrate_from_folder(a.images, a.cols, a.rows, a.square_mm, a.debug_dir, a.fix_k3,
                                         a.normalize_orientation, a.min_images)
    except SizerError as e:
        print(f"CALIBRATION FAILED: {e}\nHint: {e.hint}")
        sys.exit(2)
    save_calibration(cal, a.out)
    print(f"Images used: {len(rep['used'])}   skipped: {len(rep['skipped'])}")
    for name, why in rep["skipped"]:
        print(f"  skipped {name}: {why}")
    print(f"Image size: {cal.image_size[0]}x{cal.image_size[1]}")
    print(f"RMS reprojection error: {cal.rms:.3f} px   (rule of thumb: ideally < 0.5-1.0 px)")
    print("Camera matrix K:\n", np.array2string(cal.K, precision=2, suppress_small=True))
    print("Distortion [k1 k2 p1 p2 k3]:", np.array2string(cal.dist, precision=4))
    print("Per-image RMS (px):")
    for n, e in zip(rep["used"], cal.per_view_errors):
        print(f"  {n:30s} {e:.3f}")
    print("Image-region coverage (3x3, True = corners seen there):\n", rep["grid"])
    for w in rep["warnings"]:
        print("WARNING:", w)
    # undistortion preview on the first image: straight lines should look straight
    import os
    first = cal.prepare(cv2.imread(os.path.join(a.images, rep["used"][0])))
    und = cal.undistort(first)
    prev = np.hstack([first, und])
    os.makedirs(a.debug_dir, exist_ok=True)
    pth = os.path.join(a.debug_dir, "undistort_preview.jpg")
    cv2.imwrite(pth, prev)
    print(f"Saved: {a.out}\nPreview (left original, right undistorted): {pth}")


if __name__ == "__main__":
    main()

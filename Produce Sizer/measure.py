"""Measure produce size from one or more photos.

ArUco reference (recommended):
  python measure.py data/photos/date01.jpg --ref aruco --marker-mm 60
Card/rectangle reference (click 4 corners):
  python measure.py data/photos/tomato01.jpg --ref card --card-mm 85.6 53.98
Several photos:  python measure.py data/photos/*.jpg --ref aruco --marker-mm 60
"""
import argparse
import glob
import sys

import cv2

from sizer.calibration import load_calibration
from sizer.config import Config
from sizer.errors import SizerError
from sizer.io_utils import RESULT_FIELDS, append_row
from sizer.pipeline import process_image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="photo path(s); wildcards allowed")
    ap.add_argument("--calib", default="calibration/camera_calibration.json")
    ap.add_argument("--ref", choices=["aruco", "card"], default="aruco")
    ap.add_argument("--marker-mm", type=float, help="MEASURED black-square side of the printed marker")
    ap.add_argument("--card-mm", type=float, nargs=2, default=[85.6, 53.98], metavar=("W", "H"),
                    help="card width/height in mm (default: ISO credit card 85.60 x 53.98)")
    ap.add_argument("--ref-corners", help='"x1,y1,...,x4,y4" in UNDISTORTED image pixels (TL,TR,BR,BL); skips clicking')
    ap.add_argument("--method", choices=["otsu", "grabcut"], default="otsu")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--camera-height-mm", type=float, help="optional: lens height above the table")
    ap.add_argument("--object-height-mm", type=float, help="optional: thickness/height of the produce")
    ap.add_argument("--ignore-quality", action="store_true", help="blur/dark checks become warnings")
    ap.add_argument("--show", action="store_true", help="open the annotated result in a window")
    a = ap.parse_args()

    cfg = Config(strict_quality=not a.ignore_quality)
    paths = []
    for p in a.images:
        paths += sorted(glob.glob(p)) or [p]
    corners = [float(v) for v in a.ref_corners.split(",")] if a.ref_corners else None
    try:
        cal = load_calibration(a.calib)
    except SizerError as e:
        print(f"CALIBRATION ERROR: {e}\nHint: {e.hint}")
        sys.exit(2)

    n_fail = 0
    csv_path = f"{a.out}/results.csv"
    for p in paths:
        stem = p.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]
        try:
            r = process_image(p, cal, cfg, a.ref, a.marker_mm, tuple(a.card_mm), corners, a.method, a.out,
                              a.camera_height_mm, a.object_height_mm, interactive=True)
            print(f"\n{p}\n  Length : {r['length_mm']:.1f} mm  (sensitivity to ref-corner error: "
                  f"+/-{r['sens_length_std_mm']:.2f} mm 1-sigma, ASSUMED {r['assumed_ref_sigma_px']} px)")
            print(f"  Width  : {r['width_mm']:.1f} mm  (+/-{r['sens_width_std_mm']:.2f} mm)")
            print(f"  Area   : {r['area_mm2']:.0f} mm^2   | 1 px = {r['mm_per_px_object']:.3f} mm at the object")
            if r["height_corrected"]:
                hc = r["height_corrected"]
                print(f"  Height-corrected (approx): L={hc['length_mm']:.1f} mm, W={hc['width_mm']:.1f} mm")
            print(f"  Reliability flag: {r['reliability']}   (accuracy NOT validated)")
            for w in r["warnings"]:
                print("  WARNING:", w)
            print(f"  Details: {r['output_dir']}/annotated.png")
            row = dict(r, warnings=" | ".join(r["warnings"]), error="")
            append_row(csv_path, row, RESULT_FIELDS)
            if a.show:
                cv2.imshow("annotated (any key to close)", cv2.imread(f"{r['output_dir']}/annotated.png"))
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        except SizerError as e:
            n_fail += 1
            print(f"\n{p}\n  FAILED ({type(e).__name__}): {e}\n  Hint: {e.hint}\n  Debug images: {a.out}/{stem}/")
            append_row(csv_path, {"image": stem, "status": "failed", "ref_mode": a.ref, "method": a.method,
                                  "error": f"{type(e).__name__}: {e}"}, RESULT_FIELDS)
    print(f"\nDone: {len(paths) - n_fail} ok, {n_fail} failed. Table: {csv_path}")
    sys.exit(2 if n_fail else 0)


if __name__ == "__main__":
    main()

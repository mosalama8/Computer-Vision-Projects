"""Measure SEVERAL pieces of produce in one photo using two marks on a ruler as the scale.

1. Open the photo in Paint (or any viewer that shows pixel coordinates).
2. Note the pixel (x, y) of two marks far apart on the ruler, e.g. the 0 cm and 20 cm graduations.
3. Run (coordinates are in the ORIGINAL photo's pixels):
   python measure_multi.py data/photos/p3.jpeg --scale-points 842,1135,832,214 --scale-mm 200
"""
import argparse
import sys

from sizer.calibration import load_calibration
from sizer.config import Config
from sizer.errors import SizerError
from sizer.io_utils import append_row
from sizer.multi import process_multi

FIELDS = ["image", "id", "length_mm", "width_mm", "area_mm2", "scale_sens_length_mm", "scale_sens_width_mm",
          "solidity", "flags"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--calib", default="calibration/camera_calibration.json")
    ap.add_argument("--scale-points", required=True, help='"x1,y1,x2,y2" original-photo pixels of two ruler marks')
    ap.add_argument("--scale-mm", type=float, required=True, help="real distance between the two marks, mm")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--camera-height-mm", type=float)
    ap.add_argument("--object-height-mm", type=float)
    ap.add_argument("--ignore-quality", action="store_true")
    a = ap.parse_args()
    cfg = Config(strict_quality=not a.ignore_quality)
    try:
        pts = [float(v) for v in a.scale_points.split(",")]
        if len(pts) != 4:
            raise ValueError
        cal = load_calibration(a.calib)
        r = process_multi(a.image, cal, cfg, pts, a.scale_mm, a.out, a.camera_height_mm, a.object_height_mm)
    except ValueError:
        print('--scale-points must be "x1,y1,x2,y2"')
        sys.exit(2)
    except SizerError as e:
        print(f"FAILED ({type(e).__name__}): {e}\nHint: {e.hint}")
        sys.exit(2)
    print(f"Scale: {r['mm_per_px']:.4f} mm/px  (picking sensitivity ~{r['scale_rel_sd'] * 100:.2f}% 1-sigma, "
          f"ASSUMED {r['assumed_pick_sigma_px']} px)")
    for o in r["objects"]:
        print(f"  #{o['id']}: L={o['length_mm']:.1f} mm  W={o['width_mm']:.1f} mm  A={o['area_mm2']:.0f} mm^2"
              + ("   FLAGS: " + "; ".join(o["flags"]) if o["flags"] else ""))
        append_row(f"{a.out}/results_multi.csv", dict(o, image=r["image"], flags=" | ".join(o["flags"])), FIELDS)
    for sk in r["skipped"]:
        print(f"  skipped region ({sk['area_px']} px): {sk['reason']}")
    for w in r["warnings"]:
        print("WARNING:", w)
    print(f"Annotated image: {r['output_dir']}/annotated.png")


if __name__ == "__main__":
    main()

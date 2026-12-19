"""Create a printable ArUco reference marker (DICT_4X4_50, id 0).

  python generate_marker.py --marker-mm 60
Print the PNG so that the BLACK SQUARE has the requested size, then MEASURE the printed square
with a ruler/caliper and pass that measured value to measure.py as --marker-mm.
"""
import argparse

import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--marker-mm", type=float, default=60.0, help="desired black-square side in mm")
    ap.add_argument("--out", default="marker_id0.png")
    a = ap.parse_args()
    px, border = 600, 150
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m = cv2.aruco.generateImageMarker(dic, 0, px)
    m = cv2.copyMakeBorder(m, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(a.out, m)
    total = a.marker_mm * m.shape[1] / px
    print(f"Saved {a.out} ({m.shape[1]}x{m.shape[0]} px).")
    print(f"Print it at 100% scale so the WHOLE image is {total:.1f} mm wide (black square = {a.marker_mm} mm).")
    print("In Word: Insert > Picture, keep aspect ratio locked, set Width = "
          f"{total:.1f} mm, print at 100% (no fit-to-page). Then MEASURE the printed black square and use THAT value.")


if __name__ == "__main__":
    main()

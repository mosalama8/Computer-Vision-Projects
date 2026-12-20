import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import cv2
from app.common import load_json

def main():
    parser = argparse.ArgumentParser(description="Generate a printable ArUco marker.")
    parser.add_argument("--id", type=int, default=0, help="Marker ID")
    parser.add_argument("--size", type=int, default=600, help="Image size in pixels")
    args = parser.parse_args()

    settings = load_json("config/settings.json")
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(
        getattr(aruco, settings["aruco_dictionary"])
    )
    marker_id_limit = getattr(dictionary, "bytesList").shape[0]
    if not 0 <= args.id < marker_id_limit:
        raise ValueError(f"Marker ID must be between 0 and {marker_id_limit - 1}.")
    if hasattr(aruco, "generateImageMarker"):
        image = aruco.generateImageMarker(dictionary, args.id, args.size)
    else:
        image = aruco.drawMarker(dictionary, args.id, args.size)
    output = ROOT / "markers" / "generated" / f"aruco_{args.id}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), image)
    print(f"Saved marker image: {output}")
    print(f"Print at the physical side length configured in settings: {settings['marker_size_m']} m.")
    print("Measure the printed black marker square; do not assume printer scaling is exact.")

if __name__ == "__main__":
    main()

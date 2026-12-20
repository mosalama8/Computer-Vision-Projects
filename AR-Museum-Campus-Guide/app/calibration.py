from pathlib import Path
import numpy as np

def load_calibration(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {path}. Run scripts/calibrate_camera.py first."
        )
    data = np.load(path)
    return data["camera_matrix"], data["dist_coeffs"], tuple(data["image_size"])

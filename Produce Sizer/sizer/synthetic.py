"""Synthetic test scene with KNOWN dimensions (used by tests and the demo).

This is NOT evidence of real-world accuracy; it only checks that the code is self-consistent.
"""
import cv2
import numpy as np

PX_PER_MM = 4


def make_scene(marker_mm=50.0, obj_len=120.0, obj_wid=80.0, angle=30.0, tilt=True, seed=0,
               obj_center_mm=(250, 170), bg=(205, 205, 205), color=(40, 40, 200), noise=3.0):
    W, H = 1600, 1200  # plane canvas: 400 mm x 300 mm
    plane = np.full((H, W, 3), bg, np.uint8)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    msz = int(marker_mm * PX_PER_MM)
    m = cv2.aruco.generateImageMarker(dic, 0, msz)
    qz = 10 * PX_PER_MM
    m = cv2.copyMakeBorder(m, qz, qz, qz, qz, cv2.BORDER_CONSTANT, value=255)
    x0, y0 = 40 * PX_PER_MM, 40 * PX_PER_MM
    plane[y0 - qz:y0 + msz + qz, x0 - qz:x0 + msz + qz] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    if obj_len:
        c = (int(obj_center_mm[0] * PX_PER_MM), int(obj_center_mm[1] * PX_PER_MM))
        cv2.ellipse(plane, c, (int(obj_len / 2 * PX_PER_MM), int(obj_wid / 2 * PX_PER_MM)), angle, 0, 360,
                    color, -1, cv2.LINE_AA)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[120, 80], [1480, 130], [1560, 1120], [60, 1080]]) if tilt else \
        np.float32([[100, 100], [1500, 100], [1500, 1100], [100, 1100]])
    Hw = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(plane, Hw, (W, H), flags=cv2.INTER_LINEAR, borderValue=bg)
    rng = np.random.default_rng(seed)
    img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    truth = {"length_mm": obj_len, "width_mm": obj_wid, "marker_mm": marker_mm}
    return img, truth


def identity_calibration(size=(1600, 1200)):
    from .calibration import Calibration
    K = np.array([[1500.0, 0, size[0] / 2], [0, 1500.0, size[1] / 2], [0, 0, 1]])
    return Calibration(K, np.zeros(5), size, rms=0.0, board={"note": "synthetic, no distortion"})

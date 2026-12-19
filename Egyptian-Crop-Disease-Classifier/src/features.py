import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from src.common import read_rgb

def extract_features(image_path, hsv_bins=(8, 8, 8), lbp_points=24, lbp_radius=3):
    """Return concatenated HSV histogram and normalized LBP histogram."""
    rgb = read_rgb(image_path)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(hsv_bins),
                        [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, lbp_points, lbp_radius, method="uniform")
    n_bins = lbp_points + 2
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1),
                               range=(0, n_bins))
    lbp_hist = lbp_hist.astype("float32")
    lbp_hist /= (lbp_hist.sum() + 1e-7)
    return np.concatenate([hist.astype("float32"), lbp_hist])

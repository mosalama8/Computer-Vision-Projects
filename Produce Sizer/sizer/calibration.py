"""Camera calibration (chessboard) + saving/loading/validating the result."""
import datetime
import glob
import json
import os

import cv2
import numpy as np

from .config import Config
from .errors import CalibrationError

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


class Calibration:
    def __init__(self, K, dist, image_size, rms=float("nan"), per_view_errors=None,
                 board=None, created="", normalize_orientation=False):
        self.K = np.asarray(K, np.float64)
        self.dist = np.asarray(dist, np.float64).reshape(-1)
        self.image_size = (int(image_size[0]), int(image_size[1]))  # (width, height)
        self.rms = float(rms)
        self.per_view_errors = list(per_view_errors or [])
        self.board = board or {}
        self.created = created
        self.normalize_orientation = bool(normalize_orientation)

    def prepare(self, img):
        """Apply the same orientation rule that was used in calibration (portrait -> landscape)."""
        if self.normalize_orientation and img.shape[0] > img.shape[1]:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        return img

    def rescaled_for(self, w, h):
        """Calibration for a RESIZED (not cropped) version of the calibration images, e.g. WhatsApp downscaling.
        Valid only if the photo has the same field of view as the calibration photos."""
        cw, ch = self.image_size
        sx, sy = w / cw, h / ch
        if abs(sx - sy) / sx > 0.01:
            raise CalibrationError(
                f"Photo {w}x{h} does not have the same aspect ratio as the calibration {cw}x{ch}.",
                hint="The photo was cropped or taken in a different mode; recalibrate for it.")
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        return Calibration(K, self.dist, (w, h), self.rms, self.per_view_errors, self.board,
                           self.created, self.normalize_orientation)

    def new_camera_matrix(self):
        newK, _ = cv2.getOptimalNewCameraMatrix(self.K, self.dist, self.image_size, 0, self.image_size)
        return newK

    def undistort(self, img):
        return cv2.undistort(img, self.K, self.dist, None, self.new_camera_matrix())

    def quality_warnings(self, cfg: Config):
        w, h = self.image_size
        out = []
        if np.isfinite(self.rms) and self.rms > cfg.max_rms_warn:
            out.append(f"Calibration RMS reprojection error is {self.rms:.2f} px (> {cfg.max_rms_warn} px heuristic).")
        cx, cy = self.K[0, 2], self.K[1, 2]
        if not (0.35 * w < cx < 0.65 * w and 0.35 * h < cy < 0.65 * h):
            out.append("Principal point is far from the image centre: calibration may be poor.")
        return out


def list_images(folder):
    if not os.path.isdir(folder):
        raise CalibrationError(f"Folder not found: {folder}")
    files = [f for f in sorted(glob.glob(os.path.join(folder, "*"))) if f.lower().endswith(IMG_EXT)]
    return files


def calibrate_from_folder(folder, cols, rows, square_mm, debug_dir=None, fix_k3=False,
                          normalize_orientation=False, min_images=10):
    """cols, rows = number of INNER corners (a board with 10x7 squares has 9x6 inner corners)."""
    files = list_images(folder)
    if not files:
        raise CalibrationError(f"No images found in {folder}")
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    objpoints, imgpoints, used, skipped = [], [], [], []
    size = None
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
    for f in files:
        img = cv2.imread(f)
        if img is None:
            skipped.append((os.path.basename(f), "unreadable"))
            continue
        if normalize_orientation and img.shape[0] > img.shape[1]:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        s = (gray.shape[1], gray.shape[0])
        if size is None:
            size = s
        elif s != size:
            skipped.append((os.path.basename(f), f"size {s} differs from {size}"))
            continue
        ok, corners = cv2.findChessboardCorners(
            gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
        else:  # more robust (but slower) detector as fallback; already sub-pixel accurate
            try:
                ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows),
                                                          cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
            except cv2.error:
                ok = False
        if not ok:
            skipped.append((os.path.basename(f), "chessboard not found"))
            continue
        objpoints.append(objp)
        imgpoints.append(corners)
        used.append(os.path.basename(f))
        if debug_dir:
            vis = img.copy()
            cv2.drawChessboardCorners(vis, (cols, rows), corners, True)
            cv2.imwrite(os.path.join(debug_dir, "corners_" + os.path.basename(f) + ".jpg"), vis)
    if len(used) < min_images:
        raise CalibrationError(
            f"Only {len(used)} usable calibration images (need at least {min_images}, 15-25 recommended). Skipped: {skipped}",
            hint="Take more images of the printed board: different tilts, distances and positions.")
    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, size, None, None, flags=flags)
    per_view = []
    for op, ip, rv, tv in zip(objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, dist)
        d = ip.reshape(-1, 2) - proj.reshape(-1, 2)
        per_view.append(float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))))
    # coverage: which cells of a 3x3 grid contain at least one detected corner?
    grid = np.zeros((3, 3), bool)
    for ip in imgpoints:
        pts = ip.reshape(-1, 2)
        gx = np.clip((pts[:, 0] / size[0] * 3).astype(int), 0, 2)
        gy = np.clip((pts[:, 1] / size[1] * 3).astype(int), 0, 2)
        grid[gy, gx] = True
    warnings = []
    if grid.sum() < 8:
        warnings.append(f"Calibration corners cover only {int(grid.sum())}/9 image regions; move the board to the missing areas/edges.")
    if len(used) < 15:
        warnings.append(f"Only {len(used)} images used; 15-25 is recommended, so treat K/distortion as less certain.")
    if normalize_orientation:
        warnings.append("Portrait images were rotated to landscape; check the per-image errors for outliers.")
    worst = int(np.argmax(per_view))
    if per_view[worst] > 2.0 * max(rms, 1e-6) and per_view[worst] > 0.7:
        warnings.append(f"View '{used[worst]}' has a much larger error ({per_view[worst]:.2f} px); consider deleting it and re-running.")
    if rms > 1.0:
        warnings.append(f"RMS error {rms:.2f} px is above the 1 px rule of thumb.")
    cal = Calibration(K, dist, size, rms, per_view,
                      {"cols": cols, "rows": rows, "square_mm": float(square_mm), "files_used": used},
                      datetime.datetime.now().isoformat(timespec="seconds"), normalize_orientation)
    report = {"used": used, "skipped": skipped, "warnings": warnings, "grid": grid}
    return cal, report


def save_calibration(cal: Calibration, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = {
        "camera_matrix": cal.K.tolist(),
        "dist_coeffs": cal.dist.tolist(),
        "image_size": list(cal.image_size),
        "rms": cal.rms,
        "per_view_errors": cal.per_view_errors,
        "board": cal.board,
        "created": cal.created,
        "normalize_orientation": cal.normalize_orientation,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def load_calibration(path) -> Calibration:
    if not os.path.isfile(path):
        raise CalibrationError(f"Calibration file not found: {path}",
                               hint="Run: python calibrate.py --images data/calibration_images --cols 9 --rows 6 --square-mm <measured size>")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, json.JSONDecodeError) as e:
        raise CalibrationError(f"Cannot read calibration file: {e}")
    for key in ("camera_matrix", "dist_coeffs", "image_size"):
        if key not in d:
            raise CalibrationError(f"Calibration file is missing '{key}'.")
    try:
        K = np.array(d["camera_matrix"], np.float64)
        dist = np.array(d["dist_coeffs"], np.float64).reshape(-1)
        size = tuple(int(v) for v in d["image_size"])
    except (ValueError, TypeError):
        raise CalibrationError("Calibration file has malformed numbers.")
    if K.shape != (3, 3) or len(size) != 2 or min(size) <= 0:
        raise CalibrationError("Calibration file has wrong shapes (camera_matrix must be 3x3, image_size [w,h]).")
    if dist.size < 4 or not (np.isfinite(K).all() and np.isfinite(dist).all()):
        raise CalibrationError("Calibration contains NaN/inf or too few distortion coefficients.")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise CalibrationError("Calibration focal lengths must be positive.")
    return Calibration(K, dist, size, d.get("rms", float("nan")), d.get("per_view_errors"),
                       d.get("board"), d.get("created", ""), d.get("normalize_orientation", False))

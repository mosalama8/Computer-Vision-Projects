"""Convert the mask outline to millimetres with the plane homography and extract dimensions.

length = maximum Feret diameter (largest distance between two outline points)
width  = extent of the outline perpendicular to the length axis
area   = polygon area of the outline
All values are in the table plane (Z = 0). See PLAN.md for the effect of object height.
"""
import cv2
import numpy as np

from .config import Config
from .errors import SegmentationError


def _contour(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)


def _dims(contour_px, H):
    mm = cv2.perspectiveTransform(contour_px.reshape(-1, 1, 2), H).reshape(-1, 2).astype(np.float32)
    hull = cv2.convexHull(mm).reshape(-1, 2)
    D = np.linalg.norm(hull[:, None, :] - hull[None, :, :], axis=2)
    i, j = np.unravel_index(np.argmax(D), D.shape)
    length = float(D[i, j])
    axis = (hull[j] - hull[i]) / max(length, 1e-9)
    perp = np.array([-axis[1], axis[0]], np.float32)
    proj = hull @ perp
    width = float(proj.max() - proj.min())
    area = float(cv2.contourArea(mm))
    p0 = hull[int(np.argmin(proj))]
    return length, width, area, (hull[i], hull[j]), (p0, p0 + perp * width)


def local_scale(H, p):
    p = np.asarray(p, np.float32)
    pts = np.array([p, p + [1, 0], p + [0, 1]], np.float32).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return float(np.sqrt(np.linalg.norm(q[1] - q[0]) * np.linalg.norm(q[2] - q[0])))  # mm per pixel


class Measurement:
    pass


def measure(mask, ref, cfg: Config, camera_height_mm=None, object_height_mm=None):
    if mask.sum() == 0:
        raise SegmentationError("Empty mask.")
    contour = _contour(mask)
    L, W, A, len_pts_mm, wid_pts_mm = _dims(contour, ref.H)
    Hinv = np.linalg.inv(ref.H)

    def to_px(pts):
        return cv2.perspectiveTransform(np.array(pts, np.float32).reshape(-1, 1, 2), Hinv).reshape(-1, 2)

    m = Measurement()
    m.length_mm, m.width_mm, m.area_mm2 = L, W, A
    m.len_pts_px, m.wid_pts_px = to_px(len_pts_mm), to_px(wid_pts_mm)
    M = cv2.moments(mask, True)
    centroid = (M["m10"] / M["m00"], M["m01"] / M["m00"])
    m.scale_obj = local_scale(ref.H, centroid)
    m.scale_ref = local_scale(ref.H, ref.image_pts.mean(axis=0))
    m.scale_ratio = m.scale_obj / m.scale_ref
    m.warnings = []
    if abs(m.scale_ratio - 1.0) > cfg.scale_ratio_warn:
        m.warnings.append(f"Strong perspective: scale at the object differs from scale at the reference by "
                          f"{(m.scale_ratio - 1) * 100:+.1f}% (this is corrected for the table plane only).")
    # Sensitivity to reference-corner error (Monte Carlo, ASSUMED sigma - NOT a full uncertainty budget)
    rng = np.random.default_rng(cfg.seed)
    Ls, Ws = [], []
    for _ in range(cfg.mc_samples):
        pert = (ref.image_pts + rng.normal(0, cfg.ref_sigma_px, (4, 2))).astype(np.float32)
        Hp = cv2.getPerspectiveTransform(pert, ref.world_pts)
        l, w, _, _, _ = _dims(contour, Hp)
        Ls.append(l)
        Ws.append(w)
    m.sens_length_std, m.sens_width_std = float(np.std(Ls)), float(np.std(Ws))
    m.ref_sigma_px = cfg.ref_sigma_px
    # Optional first-order correction for object height (see PLAN.md section 4.6)
    m.corrected = None
    if camera_height_mm is not None and object_height_mm is not None:
        if object_height_mm / 2 >= camera_height_mm or camera_height_mm <= 0:
            raise SegmentationError("camera-height-mm must be larger than half the object height.")
        f = (camera_height_mm - object_height_mm / 2.0) / camera_height_mm
        m.corrected = {"factor": f, "length_mm": L * f, "width_mm": W * f, "area_mm2": A * f * f}
    else:
        m.warnings.append("Object height not corrected: a raised object appears larger than the table-plane scale "
                          "implies (about h/(2Z) for a camera at height Z).")
    m.reliability = "good" if not m.warnings else "caution"
    return m

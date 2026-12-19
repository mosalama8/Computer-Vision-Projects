"""Produce segmentation.

MVP method ("otsu"): background-colour distance + Otsu threshold.
  1. Learn the background colour (CIELAB median) from a ring along the image border.
  2. d(x) = colour distance of each pixel to that background (brightness down-weighted -> less shadow).
  3. Otsu picks the threshold that best splits d into background / object.
  4. Morphological clean-up, keep ONE connected component, fill holes.
Optional method ("grabcut"): refine the Otsu mask with GrabCut (slower, helps with soft edges).
"""
import cv2
import numpy as np

from .config import Config
from .errors import (IncompleteSegmentationError, MultipleObjectsError, SegmentationError)


class Segmentation:
    def __init__(self, mask, dist_vis, threshold_de, warnings):
        self.mask = mask
        self.dist_vis = dist_vis
        self.threshold_de = threshold_de
        self.warnings = warnings


def _poly_mask(shape, poly, expand):
    c = poly.mean(axis=0)
    p = c + (poly - c) * expand
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(p).astype(np.int32), 255)
    return m


def _kernel(h, w, frac):
    k = max(3, int(round(frac * max(h, w))) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _fill_holes(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 255, cv2.FILLED)
    return out


def _keep_one(mask, cfg: Config, check_multiple=True):
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    ids = np.arange(1, n)
    keep = areas >= cfg.min_area_frac * h * w
    areas, ids = areas[keep], ids[keep]
    if len(ids) == 0:
        raise SegmentationError("No object-sized region found.",
                                hint="Check lighting/contrast; the produce must differ in colour from the surface.")
    order = np.argsort(-areas)
    if check_multiple and len(ids) > 1 and areas[order[1]] >= cfg.second_obj_frac * areas[order[0]]:
        raise MultipleObjectsError(f"{len(ids)} separate object-sized regions found (second is "
                                   f"{areas[order[1]] / areas[order[0]] * 100:.0f}% of the largest).")
    out = np.where(labels == ids[order[0]], 255, 0).astype(np.uint8)
    return _fill_holes(out)


def _grabcut(img, init):
    h, w = init.shape
    s = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    m0 = cv2.resize(init, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    k = _kernel(*m0.shape, 0.03)
    gc = np.full(m0.shape, cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(m0, k) > 0] = cv2.GC_PR_BGD
    gc[m0 > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(m0, k) > 0] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(small, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    res = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return cv2.resize(res, (w, h), interpolation=cv2.INTER_NEAREST)


def segment(img_bgr, ref_poly, ref_expand, cfg: Config, method="otsu") -> Segmentation:
    h, w = img_bgr.shape[:2]
    excl = _poly_mask(img_bgr.shape, ref_poly, ref_expand)
    sigma = max(1.0, 0.002 * max(h, w))
    blur = cv2.GaussianBlur(img_bgr, (0, 0), sigma)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    # OpenCV 8-bit Lab: L in 0..255, a,b offset by 128. Rescale L to CIELAB units (0..100).
    lab[..., 0] *= 100.0 / 255.0
    rw = max(5, int(cfg.ring_frac * min(h, w)))
    ring = np.zeros((h, w), bool)
    ring[:rw], ring[-rw:], ring[:, :rw], ring[:, -rw:] = True, True, True, True
    ring &= excl == 0
    if ring.sum() < 500:
        raise SegmentationError("Not enough free border area to learn the background colour.")
    bg = np.median(lab[ring], axis=0)
    diff = lab - bg
    diff[..., 0] *= cfg.l_weight
    dist = np.linalg.norm(diff, axis=2)
    dist[excl > 0] = 0
    hi = float(np.percentile(dist, 99.9))
    if hi < cfg.min_contrast_de:
        raise SegmentationError(f"Very low object/background colour contrast ({hi:.1f} CIELAB units).",
                                hint="Use a surface colour that differs clearly from the produce (e.g. white/black card).")
    d8 = np.clip(dist / hi * 255.0, 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(d8[excl == 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr_de = max(float(thr) / 255.0 * hi, cfg.min_threshold_de)
    mask = ((dist > thr_de) & (excl == 0)).astype(np.uint8) * 255
    k = _kernel(h, w, 0.004)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = _keep_one(_fill_holes(mask), cfg, check_multiple=True)
    if method == "grabcut":
        refined = _grabcut(blur, mask)
        refined[excl > 0] = 0
        refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, k)
        mask = _keep_one(refined, cfg, check_multiple=False)
    elif method != "otsu":
        raise SegmentationError(f"Unknown segmentation method '{method}'.")

    warnings = []
    frac = (mask > 0).mean()
    if frac > cfg.max_area_frac:
        raise SegmentationError(f"'Object' covers {frac * 100:.0f}% of the image: background learning failed.",
                                hint="Keep the border of the photo free of produce, ruler and shadows.")
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise IncompleteSegmentationError("The segmented object touches the image border.")
    cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    solidity = cv2.contourArea(cnt) / hull_area if hull_area > 0 else 0
    if solidity < cfg.min_solidity:
        warnings.append(f"Mask is not very convex (solidity {solidity:.2f}); check for shadow, stem, or partial segmentation.")
    if (mask > 0).mean() < 0.002:
        warnings.append("Object is very small in the frame; move the camera closer for better precision.")
    return Segmentation(mask, d8, thr_de, warnings)

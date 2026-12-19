"""Circle detection (OpenCV HoughCircles) and optional edge-based refinement."""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from .config import HoughConfig
from .models import Circle
from .preprocess import Prepared


def detect_circles(prep: Prepared, cfg: HoughConfig) -> List[Circle]:
    """Run HoughCircles and return circles in ORIGINAL image coordinates."""
    h, w = prep.gray_detect.shape
    base = min(h, w)

    if cfg.min_radius_px is not None:
        rmin = cfg.min_radius_px * prep.scale
    else:
        rmin = base * cfg.min_radius_frac
    if cfg.max_radius_px is not None:
        rmax = cfg.max_radius_px * prep.scale
    else:
        rmax = base * cfg.max_radius_frac
    rmin_i = max(1, int(round(rmin)))
    rmax_i = max(rmin_i + 1, int(round(rmax)))
    min_dist = max(1.0, cfg.min_dist_factor * rmin_i)

    method = cv2.HOUGH_GRADIENT_ALT if cfg.method == "gradient_alt" else cv2.HOUGH_GRADIENT
    found = cv2.HoughCircles(
        prep.gray_detect, method, dp=cfg.dp, minDist=min_dist,
        param1=cfg.param1, param2=cfg.param2,
        minRadius=rmin_i, maxRadius=rmax_i,
    )
    if found is None:
        return []

    circles = [
        Circle(float(x) / prep.scale, float(y) / prep.scale, float(r) / prep.scale)
        for x, y, r in found[0][: cfg.max_circles]
    ]
    return circles


def refine_circle(gray: np.ndarray, c: Circle, cfg: HoughConfig) -> Circle:
    """Refine a Hough circle by fitting the strongest radial edge.

    Samples intensity along rays from the centre, takes the radius of maximum
    gradient on each ray, then fits a circle (Kasa least squares) with one
    outlier-rejection pass.  Falls back to the input circle if the fit is
    not convincing.  This is UNVALIDATED: compare against the plain Hough
    radii on your own images (scripts/validate.py) before trusting it.
    """
    h, w = gray.shape
    g = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    n = max(16, cfg.refine_rays)
    rs = np.linspace(c.r * (1 - cfg.refine_search_frac), c.r * (1 + cfg.refine_search_frac), 61)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs = (c.x + np.outer(np.cos(ang), rs)).astype(np.float32)
    ys = (c.y + np.outer(np.sin(ang), rs)).astype(np.float32)
    inside = (xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)
    samples = cv2.remap(g, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grad = np.abs(np.diff(samples, axis=1))
    inside_g = inside[:, 1:] & inside[:, :-1]
    grad[~inside_g] = 0
    idx = grad.argmax(axis=1)
    strength = grad.max(axis=1)
    r_edge = 0.5 * (rs[:-1] + rs[1:])[idx]

    ok = strength > max(2.0, 0.25 * float(np.median(strength)))
    if ok.sum() < 0.6 * n:
        return c
    px = c.x + r_edge * np.cos(ang)
    py = c.y + r_edge * np.sin(ang)
    px, py = px[ok], py[ok]

    fit = _kasa(px, py)
    if fit is None:
        return c
    for _ in range(1):  # one outlier-trimming pass
        resid = np.abs(np.hypot(px - fit.x, py - fit.y) - fit.r)
        keep = resid < max(1.5, 2.5 * float(np.median(resid)) + 0.5)
        if keep.sum() < 0.6 * n:
            return c
        refit = _kasa(px[keep], py[keep])
        if refit is None:
            return c
        fit = refit
    if abs(fit.r - c.r) > cfg.refine_search_frac * c.r or abs(fit.x - c.x) > 0.5 * c.r:
        return c
    return fit


def _kasa(x: np.ndarray, y: np.ndarray):
    """Algebraic least-squares circle fit."""
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    b = x ** 2 + y ** 2
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, k = sol
    r2 = k + cx ** 2 + cy ** 2
    if r2 <= 0:
        return None
    return Circle(float(cx), float(cy), float(np.sqrt(r2)))


# --------------------------------------------------------------------------- #
# False-circle rejection and bimetallic outer-ring completion
# --------------------------------------------------------------------------- #
def edge_profile(gray: np.ndarray, c: Circle, grad_min: float, n: int = 72,
                 tol: float = 0.12, radius: Optional[float] = None):
    """Return (support, mean_peak_gradient) for a ring of radius ``radius`` (default c.r).

    support = fraction of rays from the centre that cross a real edge within +/- tol of the
    radius.  A genuine coin outline gives ~1.0; circles fitted to texture, printing or the
    gaps between coins score much lower.  Sampling uses a fixed 1-pixel step so ``grad_min``
    (gray levels per pixel) means the same thing at any image resolution.
    """
    r0 = c.r if radius is None else radius
    h, w = gray.shape
    g = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    half = max(2.0, tol * r0)
    rs = r0 + np.arange(-half, half + 1e-9, 1.0)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs = (c.x + np.outer(np.cos(ang), rs)).astype(np.float32)
    ys = (c.y + np.outer(np.sin(ang), rs)).astype(np.float32)
    inside = ((xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)).all(axis=1)
    if inside.sum() < 0.8 * n:
        return 0.0, 0.0   # mostly outside the frame: cannot be verified
    samples = cv2.remap(g, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    peak = np.abs(np.diff(samples, axis=1)).max(axis=1)[inside]
    return float((peak > grad_min).mean()), float(peak.mean())


def edge_support(gray: np.ndarray, c: Circle, grad_min: float, n: int = 72,
                 tol: float = 0.12, radius: Optional[float] = None) -> float:
    return edge_profile(gray, c, grad_min, n, tol, radius)[0]


def complete_outer_ring(gray: np.ndarray, c: Circle, cfg: HoughConfig) -> Circle:
    """If a complete concentric ring exists 1.3-1.56x further out, use it.

    Bimetallic coins have a strong inner-disc edge; Hough can latch onto it and report
    a radius that is ~30% too small.  Plain coins have no such outer ring, so they are
    left unchanged. On the 4 real photos tried, the one real inner-disc coin scored 1.0
    and every other circle <= 0.62, so 0.8 is the default; that is a small sample.
    """
    best_ratio, best_peak = None, 0.0
    for k in np.arange(cfg.ring_ratio_min, cfg.ring_ratio_max + 1e-9, 0.02):
        sup, peak = edge_profile(gray, c, cfg.edge_grad_min, n=90, tol=0.03, radius=c.r * k)
        # among radii with a (nearly) complete edge ring, take the one with the strongest edge
        if sup >= cfg.ring_min_support and peak > best_peak:
            best_ratio, best_peak = float(k), peak
    if best_ratio is not None:
        return Circle(c.x, c.y, c.r * best_ratio)
    return c


def drop_concentric(circles: List[Circle], frac: float = 0.3) -> List[Circle]:
    """When circles share (nearly) the same centre, keep only the largest."""
    keep: List[Circle] = []
    for c in sorted(circles, key=lambda c: -c.r):
        if all(np.hypot(c.x - k.x, c.y - k.y) > frac * c.r for k in keep):
            keep.append(c)
    return keep

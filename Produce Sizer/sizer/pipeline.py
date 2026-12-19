"""End-to-end processing of ONE photo."""
import json
from pathlib import Path

import cv2
import numpy as np

from .calibration import Calibration
from .config import Config
from .errors import (BlurError, CalibrationError, ImageInputError, LightingError, SizerError)
from .measure import measure
from .reference import detect_aruco, manual_reference
from .segmentation import segment
from .visualize import annotate, draw_reference


def blur_metric(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = 1000.0 / g.shape[1]
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def check_quality(img, cfg: Config):
    warnings = []
    bm = blur_metric(img)
    if bm < cfg.blur_var_min:
        msg = f"Image looks blurry (Laplacian variance {bm:.1f} < {cfg.blur_var_min})."
        if cfg.strict_quality:
            raise BlurError(msg)
        warnings.append(msg)
    mg = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    if mg < cfg.mean_gray_min:
        msg = f"Image is very dark (mean gray {mg:.0f})."
        if cfg.strict_quality:
            raise LightingError(msg)
        warnings.append(msg)
    elif mg > cfg.mean_gray_max:
        warnings.append(f"Image is very bright / possibly overexposed (mean gray {mg:.0f}).")
    sat = float((img.min(axis=2) >= 250).mean())
    if sat > 0.40:
        warnings.append(f"{sat * 100:.0f}% of pixels are saturated white: reflections or overexposure possible.")
    return bm, warnings


def _py(o):
    if isinstance(o, dict):
        return {k: _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def process_image(image_path, cal: Calibration, cfg: Config, ref_mode="aruco", marker_mm=None,
                  card_mm=(85.6, 53.98), ref_corners=None, method="otsu", out_root="outputs",
                  camera_height_mm=None, object_height_mm=None, interactive=True):
    image_path = Path(image_path)
    out_dir = Path(out_root) / image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if not image_path.is_file():
            raise ImageInputError(f"Image not found: {image_path}")
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise ImageInputError(f"Cannot decode image: {image_path}")
        warnings = list(cal.quality_warnings(cfg))
        img = cal.prepare(img)
        h, w = img.shape[:2]
        if (w, h) != cal.image_size:
            raise CalibrationError(
                f"Photo size {w}x{h} differs from calibration size {cal.image_size[0]}x{cal.image_size[1]}.",
                hint="Use the same camera, resolution, orientation and zoom as for calibration (no digital zoom).")
        bm, qw = check_quality(img, cfg)
        warnings += qw
        und = cal.undistort(img)
        cv2.imwrite(str(out_dir / "undistorted.png"), und)

        if ref_mode == "aruco":
            ref = detect_aruco(und, marker_mm, cfg)
        elif ref_mode == "card":
            ref = manual_reference(und, card_mm, cfg, ref_corners, interactive)
            (out_dir / "ref_corners.txt").write_text(",".join(f"{v:.1f}" for v in ref.image_pts.reshape(-1)))
        else:
            raise ImageInputError(f"Unknown reference mode '{ref_mode}'.")
        warnings += ref.warnings
        cv2.imwrite(str(out_dir / "reference.png"), draw_reference(und, ref))

        seg = segment(und, ref.image_pts, ref.expand, cfg, method)
        warnings += seg.warnings
        cv2.imwrite(str(out_dir / "distance.png"), seg.dist_vis)
        cv2.imwrite(str(out_dir / "mask.png"), seg.mask)

        m = measure(seg.mask, ref, cfg, camera_height_mm, object_height_mm)
        warnings += m.warnings
        m.reliability = "good" if not warnings else "caution"
        cv2.imwrite(str(out_dir / "annotated.png"), annotate(und, ref, seg.mask, m, warnings))

        result = {
            "image": image_path.stem, "status": "ok", "ref_mode": ref_mode, "method": method,
            "length_mm": m.length_mm, "width_mm": m.width_mm, "area_mm2": m.area_mm2,
            "mm_per_px_object": m.scale_obj, "scale_ratio_obj_vs_ref": m.scale_ratio,
            "sens_length_std_mm": m.sens_length_std, "sens_width_std_mm": m.sens_width_std,
            "assumed_ref_sigma_px": m.ref_sigma_px, "blur_metric": bm,
            "otsu_threshold_de": seg.threshold_de, "height_corrected": m.corrected,
            "reliability": m.reliability, "warnings": warnings, "output_dir": str(out_dir),
            "note": "Accuracy NOT validated; compare against ruler measurements with evaluate.py.",
        }
        (out_dir / "result.json").write_text(json.dumps(_py(result), indent=2), encoding="utf-8")
        return result
    except SizerError as e:
        (out_dir / "failure.txt").write_text(f"{type(e).__name__}: {e}\nHint: {e.hint}\n", encoding="utf-8")
        raise

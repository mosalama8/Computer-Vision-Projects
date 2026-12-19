"""MULTI-OBJECT mode with a two-point scale (e.g. two graduation marks on a ruler).

Differences from the single-object MVP (read the limitations!):
  * Scale = known distance between two picked points / their pixel distance (after undistortion).
    This is ONE number for the whole image: it assumes the camera looks (nearly) straight down.
    Unlike the 4-point homography it cannot correct camera tilt.
  * Every red-ish connected region is measured; non-red regions (ruler, paper edge) are ignored.
  * Objects touching the image border, or that look merged (low solidity), are reported but not trusted.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .calibration import Calibration
from .config import Config
from .errors import ImageInputError, SegmentationError, SizerError
from .measure import _dims
from .pipeline import check_quality, _py
from .segmentation import _fill_holes, _kernel


def segment_all(img_bgr, cfg: Config):
    h, w = img_bgr.shape[:2]
    blur = cv2.GaussianBlur(img_bgr, (0, 0), max(1.0, 0.002 * max(h, w)))
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    rw = max(5, int(cfg.ring_frac * min(h, w)))
    ring = np.zeros((h, w), bool)
    ring[:rw], ring[-rw:], ring[:, :rw], ring[:, -rw:] = True, True, True, True
    bg = np.median(lab[ring], axis=0)
    diff = lab - bg
    diff[..., 0] *= cfg.l_weight
    dist = np.linalg.norm(diff, axis=2)
    hi = float(np.percentile(dist, 99.9))
    if hi < cfg.min_contrast_de:
        raise SegmentationError(f"Very low object/background colour contrast ({hi:.1f}).")
    d8 = np.clip(dist / hi * 255.0, 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(d8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr_de = max(float(thr) / 255.0 * hi, cfg.min_threshold_de)
    mask = (dist > thr_de).astype(np.uint8) * 255
    k = _kernel(h, w, 0.004)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = _fill_holes(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < cfg.min_area_frac * h * w:
            continue
        m = (labels == i).astype(np.uint8) * 255
        a_diff = float(lab[..., 1][labels == i].mean() - bg[1])
        b_diff = float(lab[..., 2][labels == i].mean() - bg[2])
        cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        hull_a = cv2.contourArea(cv2.convexHull(cnt))
        x, y, bw, bh = cv2.boundingRect(cnt)
        comps.append({"mask": m, "contour": cnt.reshape(-1, 2).astype(np.float32), "area_px": area,
                      "a_diff": a_diff, "b_diff": b_diff,
                      "red": (a_diff > cfg.red_a_min) or (b_diff > cfg.yellow_b_min),
                      "solidity": float(cv2.contourArea(cnt) / hull_a) if hull_a > 0 else 0.0,
                      "touches_border": bool(x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1)})
    return comps, d8, thr_de


def _put(img, txt, org, scale, color):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def process_multi(image_path, cal: Calibration, cfg: Config, scale_pts_orig, scale_mm,
                  out_root="outputs", camera_height_mm=None, object_height_mm=None):
    image_path = Path(image_path)
    out_dir = Path(out_root) / (image_path.stem + "_multi")
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        img0 = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img0 is None:
            raise ImageInputError(f"Cannot read image: {image_path}")
        h0, w0 = img0.shape[:2]
        img = cal.prepare(img0)
        rotated = img.shape[:2] != img0.shape[:2]
        h, w = img.shape[:2]
        cal2 = cal if (w, h) == cal.image_size else cal.rescaled_for(w, h)
        bm, warnings = check_quality(img, cfg)
        warnings = list(cal.quality_warnings(cfg)) + warnings
        if (w, h) != cal.image_size:
            warnings.append(f"Calibration rescaled from {cal.image_size} to {(w, h)}: valid only if the photo is a "
                            "resized copy (same field of view) of what the calibration images looked like.")
        und = cal2.undistort(img)
        pts = np.asarray(scale_pts_orig, np.float64).reshape(2, 2)
        if rotated:  # ROTATE_90_CLOCKWISE: (x, y) -> (h0-1-y, x)
            pts = np.stack([h0 - 1 - pts[:, 1], pts[:, 0]], axis=1)
        P = cal2.new_camera_matrix()
        up = cv2.undistortPoints(pts.reshape(-1, 1, 2), cal2.K, cal2.dist, P=P).reshape(2, 2)
        dpx = float(np.linalg.norm(up[1] - up[0]))
        if dpx < 50:
            raise SizerError("The two scale points are too close together.", hint="Pick marks far apart (e.g. 0 cm and 20 cm).")
        s = scale_mm / dpx  # mm per pixel
        rng = np.random.default_rng(cfg.seed)
        ss = []
        for _ in range(cfg.mc_samples):
            q = up + rng.normal(0, cfg.scale_pick_sigma_px, (2, 2))
            ss.append(scale_mm / np.linalg.norm(q[1] - q[0]))
        rel_sd = float(np.std(ss) / s)
        warnings.append("Scale from a single two-point distance: assumes the camera looks straight down; "
                        "tilt is NOT corrected (use the marker/4-corner mode for that).")
        H = np.diag([s, s, 1.0])
        corr = None
        if camera_height_mm is not None and object_height_mm is not None:
            corr = (camera_height_mm - object_height_mm / 2.0) / camera_height_mm
        else:
            warnings.append("Object height not corrected: thick produce looks larger than the table-plane scale implies.")

        comps, d8, thr = segment_all(und, cfg)
        cv2.imwrite(str(out_dir / "undistorted.png"), und)
        vis = und.copy()
        results, skipped, labels_to_draw = [], [], []
        fs = max(0.6, w / 1600.0)
        k = 0
        for c in sorted(comps, key=lambda c: (c["contour"][:, 1].min() // 150, c["contour"][:, 0].min())):
            cnt = c["contour"].astype(np.int32).reshape(-1, 1, 2)
            if not c["red"]:
                skipped.append({"reason": "not produce-coloured (ruler/paper/other)", "area_px": c["area_px"]})
                cv2.polylines(vis, [cnt], True, (160, 160, 160), 2)
                continue
            M = cv2.moments(c["mask"], True)
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            if c["touches_border"]:
                skipped.append({"reason": "touches image border (cut off)", "area_px": c["area_px"]})
                cv2.polylines(vis, [cnt], True, (0, 0, 255), 2)
                labels_to_draw.append(("cut off", (cx - 40, cy), fs * 0.7, (0, 0, 255)))
                continue
            k += 1
            L, W, A, lp, wp = _dims(c["contour"], H)
            flags = []
            if c["solidity"] < cfg.min_solidity:
                flags.append(f"low solidity {c['solidity']:.2f}: possibly two touching pieces or a shadow merged")
            item = {"id": k, "length_mm": L, "width_mm": W, "area_mm2": A,
                    "scale_sens_length_mm": L * rel_sd, "scale_sens_width_mm": W * rel_sd,
                    "solidity": c["solidity"], "flags": flags}
            if corr is not None:
                item["length_corrected_mm"], item["width_corrected_mm"] = L * corr, W * corr
            results.append(item)
            col = (0, 165, 255) if not flags else (0, 255, 255)
            ov = vis.copy()
            cv2.drawContours(ov, [cnt], -1, col, cv2.FILLED)
            vis = cv2.addWeighted(ov, 0.3, vis, 0.7, 0)
            cv2.polylines(vis, [cnt], True, (255, 0, 0), 2)
            a_, b_ = [tuple(int(v) for v in p / s) for p in lp]
            c_, d_ = [tuple(int(v) for v in p / s) for p in wp]
            cv2.line(vis, a_, b_, (0, 0, 255), 2)
            cv2.line(vis, c_, d_, (255, 255, 0), 2)
            labels_to_draw.append((f"#{k} L{L:.0f} W{W:.0f}", (cx - 60, cy), fs * 0.8, (255, 255, 255)))
        cv2.line(vis, tuple(int(v) for v in up[0]), tuple(int(v) for v in up[1]), (0, 255, 0), 2)
        for p in up:
            cv2.circle(vis, tuple(int(v) for v in p), 6, (0, 255, 0), -1)
        labels_to_draw.append((f"scale {s:.4f} mm/px (NOT validated)", (10, int(35 * fs)), fs * 0.8, (255, 255, 255)))
        out_vis, out_mask = vis, d8
        if rotated:
            out_vis = cv2.rotate(vis, cv2.ROTATE_90_COUNTERCLOCKWISE)
            out_mask = cv2.rotate(d8, cv2.ROTATE_90_COUNTERCLOCKWISE)
            # landscape (x, y) -> original portrait: (y, w - 1 - x); text is drawn AFTER rotating back so it is upright
            labels_to_draw = [(t, ((o[1], w - 1 - o[0]) if i < len(labels_to_draw) - 1 else (10, int(35 * fs))), sc, col)
                              for i, (t, o, sc, col) in enumerate(labels_to_draw)]
        for t, o, sc, col in labels_to_draw:
            _put(out_vis, t, (int(o[0]), int(o[1])), sc, col)
        cv2.imwrite(str(out_dir / "annotated.png"), out_vis)
        cv2.imwrite(str(out_dir / "distance.png"), out_mask)
        result = {"image": image_path.stem, "mm_per_px": s, "scale_points_orig": np.asarray(scale_pts_orig).tolist(),
                  "scale_mm": scale_mm, "assumed_pick_sigma_px": cfg.scale_pick_sigma_px,
                  "scale_rel_sd": rel_sd, "objects": results, "skipped": skipped, "warnings": warnings,
                  "blur_metric": bm, "note": "Accuracy NOT validated."}
        (out_dir / "result.json").write_text(json.dumps(_py(result), indent=2), encoding="utf-8")
        result["output_dir"] = str(out_dir)
        return result
    except SizerError as e:
        (out_dir / "failure.txt").write_text(f"{type(e).__name__}: {e}\nHint: {e.hint}\n", encoding="utf-8")
        raise

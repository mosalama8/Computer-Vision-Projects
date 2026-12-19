"""Annotated output image."""
import cv2
import numpy as np


def _text(img, txt, org, scale, color, thick=2):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_reference(img, ref):
    out = img.copy()
    cv2.polylines(out, [np.round(ref.image_pts).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 3)
    for k, p in enumerate(ref.image_pts):
        cv2.circle(out, tuple(int(v) for v in p), 6, (0, 255, 255), -1)
        _text(out, "TL TR BR BL".split()[k], (int(p[0]) + 8, int(p[1]) - 8), 0.6, (0, 255, 255), 1)
    return out


def annotate(img, ref, mask, meas, banner_extra=None):
    out = draw_reference(img, ref)
    overlay = out.copy()
    overlay[mask > 0] = (0, 165, 255)
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (255, 0, 0), 2)
    fs = max(0.6, img.shape[1] / 1800.0)
    a, b = [tuple(int(v) for v in p) for p in meas.len_pts_px]
    cv2.line(out, a, b, (0, 0, 255), 3)
    c, d = [tuple(int(v) for v in p) for p in meas.wid_pts_px]
    cv2.line(out, c, d, (0, 255, 255), 3)
    mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
    _text(out, f"L={meas.length_mm:.1f} mm", mid, fs, (0, 0, 255))
    mid2 = ((c[0] + d[0]) // 2, (c[1] + d[1]) // 2)
    _text(out, f"W={meas.width_mm:.1f} mm", mid2, fs, (0, 255, 255))
    y = int(40 * fs)
    _text(out, f"Length {meas.length_mm:.1f} mm | Width {meas.width_mm:.1f} mm | Area {meas.area_mm2:.0f} mm2"
          f" | reliability: {meas.reliability}", (10, y), fs, (255, 255, 255))
    y += int(34 * fs)
    _text(out, "NOT a validated accuracy claim - see evaluate.py", (10, y), fs * 0.8, (200, 200, 200), 1)
    for wmsg in (banner_extra or [])[:4]:
        y += int(32 * fs)
        _text(out, "! " + wmsg[:110], (10, y), fs * 0.65, (0, 165, 255), 1)
    return out

"""Reference object -> homography (image pixels -> millimetres on the table plane).

Two modes:
  aruco : a printed ArUco marker (automatic, recommended)
  card  : user clicks the 4 corners of a card/rectangle of known size (fallback)
Corner order is always TOP-LEFT, TOP-RIGHT, BOTTOM-RIGHT, BOTTOM-LEFT (as seen on the object).
"""
import cv2
import numpy as np

from .config import Config
from .errors import MissingReferenceError, SizerError


class Reference:
    def __init__(self, mode, image_pts, world_pts, expand, warnings):
        self.mode = mode
        self.image_pts = np.asarray(image_pts, np.float32).reshape(4, 2)
        self.world_pts = np.asarray(world_pts, np.float32).reshape(4, 2)
        self.H = cv2.getPerspectiveTransform(self.image_pts, self.world_pts)  # px -> mm
        self.expand = expand
        self.warnings = warnings


def _signed_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _build(mode, image_pts, world_pts, expand, cfg: Config):
    p = np.asarray(image_pts, np.float32).reshape(4, 2)
    if _signed_area(p) <= 0:
        raise MissingReferenceError("Reference corners are in the wrong order (or mirrored).",
                                    hint="Click TL, TR, BR, BL as seen on the card itself.")
    if not cv2.isContourConvex(np.round(p).astype(np.int32).reshape(-1, 1, 2)):
        raise MissingReferenceError("Reference corners do not form a convex quadrilateral.")
    sides = [float(np.linalg.norm(p[i] - p[(i + 1) % 4])) for i in range(4)]
    warnings = []
    if min(sides) < cfg.min_ref_side_px:
        raise MissingReferenceError(f"Reference is too small in the image (shortest side {min(sides):.0f} px).",
                                    hint="Move the camera closer or use a bigger reference.")
    if min(sides) < cfg.warn_ref_side_px:
        warnings.append(f"Reference is small in the image (shortest side {min(sides):.0f} px): scale is less precise.")
    if mode == "aruco" and max(sides) / min(sides) > 1.6:
        warnings.append("Marker looks strongly foreshortened: camera is tilted a lot. Shoot closer to top-down.")
    return Reference(mode, p, world_pts, expand, warnings)


def detect_aruco(img_bgr, marker_mm, cfg: Config):
    if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "ArucoDetector"):
        raise SizerError("This OpenCV build has no ArucoDetector.", hint="pip install --upgrade opencv-python (>=4.8)")
    if marker_mm is None or marker_mm <= 0:
        raise MissingReferenceError("--marker-mm (printed black-square side in mm) is required for ArUco mode.")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dic, params).detectMarkers(gray)
    if ids is None or len(ids) == 0:
        raise MissingReferenceError("No ArUco marker found in the photo.",
                                    hint="Marker must be fully visible, flat, sharp, with its white border. Or use --ref card.")
    found = [c.reshape(4, 2) for c, i in zip(corners, ids.flatten()) if int(i) == cfg.marker_id]
    if not found:
        raise MissingReferenceError(f"Markers found (ids {sorted(set(int(i) for i in ids.flatten()))}) but not id {cfg.marker_id}.")
    warnings = []
    if len(found) > 1:
        warnings.append("More than one marker with the expected id; using the largest.")
    best = max(found, key=lambda c: abs(_signed_area(c)))
    s = float(marker_mm)
    world = [[0, 0], [s, 0], [s, s], [0, s]]
    ref = _build("aruco", best, world, cfg.ref_expand_aruco, cfg)
    ref.warnings = warnings + ref.warnings
    return ref


def click_corners(img_bgr, window="Reference corners"):
    """Show the image; user clicks 4 corners (TL,TR,BR,BL). Enter=accept, r=reset, Esc=cancel."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1400.0 / max(h, w))
    disp = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img_bgr
    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))

    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, on_mouse)
        while True:
            vis = disp.copy()
            for k, (x, y) in enumerate(pts):
                cv2.circle(vis, (int(x * scale), int(y * scale)), 5, (0, 255, 0), -1)
                cv2.putText(vis, str(k + 1), (int(x * scale) + 8, int(y * scale) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            msg = "Click TL, TR, BR, BL | Enter=accept  r=reset  Esc=cancel"
            cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(window, vis)
            k = cv2.waitKey(30) & 0xFF
            if k == 27:
                raise MissingReferenceError("Reference selection cancelled.")
            if k == ord("r"):
                pts.clear()
            if k in (13, 10) and len(pts) == 4:
                break
    except cv2.error:
        raise MissingReferenceError("Cannot open an OpenCV window (headless install?).",
                                    hint='Pass the corners yourself: --ref-corners "x1,y1,x2,y2,x3,y3,x4,y4"')
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass
    return np.array(pts, np.float32)


def manual_reference(img_bgr, card_mm, cfg: Config, corners=None, interactive=True):
    w_mm, h_mm = float(card_mm[0]), float(card_mm[1])
    if corners is None:
        if not interactive:
            raise MissingReferenceError("Manual reference needs --ref-corners when not interactive.")
        corners = click_corners(img_bgr)
    corners = np.asarray(corners, np.float32).reshape(4, 2)
    world = [[0, 0], [w_mm, 0], [w_mm, h_mm], [0, h_mm]]
    ref = _build("card", corners, world, cfg.ref_expand_card, cfg)
    ref.warnings.append("Manual corner clicks are less precise than ArUco (expect +/- a few px).")
    return ref

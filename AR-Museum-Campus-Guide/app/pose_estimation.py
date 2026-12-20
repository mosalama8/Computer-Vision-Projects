import cv2
import numpy as np

def marker_object_points(marker_size_m):
    half = marker_size_m / 2.0
    # Must correspond to detected image corners:
    # top-left, top-right, bottom-right, bottom-left.
    return np.array([
        [-half,  half, 0.0],
        [ half,  half, 0.0],
        [ half, -half, 0.0],
        [-half, -half, 0.0],
    ], dtype=np.float32)

def estimate_pose(corners, marker_size_m, camera_matrix, dist_coeffs):
    image_points = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    object_points = marker_object_points(marker_size_m)
    ok, rvec, tvec = cv2.solvePnP(
        object_points, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok:
        return None
    return rvec, tvec

def draw_axes(frame, rvec, tvec, camera_matrix, dist_coeffs, marker_size_m):
    axis_length = marker_size_m * 0.5
    axis = np.float32([
        [0, 0, 0],
        [axis_length, 0, 0],
        [0, axis_length, 0],
        [0, 0, -axis_length]
    ])
    image_points, _ = cv2.projectPoints(
        axis, rvec, tvec, camera_matrix, dist_coeffs
    )
    p = image_points.reshape(-1, 2).astype(int)
    origin = tuple(p[0])
    cv2.line(frame, origin, tuple(p[1]), (0, 0, 255), 3)
    cv2.line(frame, origin, tuple(p[2]), (0, 255, 0), 3)
    cv2.line(frame, origin, tuple(p[3]), (255, 0, 0), 3)

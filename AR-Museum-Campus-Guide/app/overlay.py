import cv2
import numpy as np

def draw_information_panel(frame, rvec, tvec, camera_matrix, dist_coeffs,
                           marker_size_m, exhibit, panel_scale=1.35):
    """Draw a planar information card above the marker using projected 3D corners."""
    width = marker_size_m * panel_scale
    height = width * 0.58
    gap = marker_size_m * 0.12

    # Panel lies in the marker plane, slightly above the marker.
    # Coordinates use marker-local x-right, y-up, z=0.
    panel_3d = np.float32([
        [-width / 2, marker_size_m / 2 + gap + height, 0],
        [ width / 2, marker_size_m / 2 + gap + height, 0],
        [ width / 2, marker_size_m / 2 + gap, 0],
        [-width / 2, marker_size_m / 2 + gap, 0],
    ])
    projected, _ = cv2.projectPoints(
        panel_3d, rvec, tvec, camera_matrix, dist_coeffs
    )
    pts = projected.reshape(-1, 2).astype(np.int32)

    # A semi-transparent quadrilateral and simple text.
    overlay = frame.copy()
    cv2.fillConvexPoly(overlay, pts, (24, 37, 54))
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.polylines(frame, [pts], True, (80, 190, 120), 2, cv2.LINE_AA)

    # Text is drawn only when the projected panel is sufficiently inside the frame.
    x, y = pts[0]
    if 0 <= x < frame.shape[1] - 20 and 20 <= y < frame.shape[0] - 10:
        cv2.putText(frame, str(exhibit.get("title", "Exhibit")),
                    (x + 10, y + 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2, cv2.LINE_AA)
        description = str(exhibit.get("description", ""))[:55]
        cv2.putText(frame, description, (x + 10, y + 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (225, 235, 240), 1, cv2.LINE_AA)

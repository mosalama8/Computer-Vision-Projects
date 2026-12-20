import cv2
from app.common import ROOT, load_json
from app.camera import Camera
from app.detector import create_aruco_detector, detect_markers
from app.calibration import load_calibration
from app.pose_estimation import estimate_pose, draw_axes
from app.overlay import draw_information_panel
from app.tracking import PoseSmoother

def main():
    settings = load_json("config/settings.json")
    exhibits = load_json("config/exhibits.json")
    calibration_path = ROOT / settings["calibration_file"]
    camera_matrix, dist_coeffs, calibrated_size = load_calibration(calibration_path)

    camera = Camera(settings["camera_index"],
                    settings["camera_width"], settings["camera_height"])
    detector = create_aruco_detector(settings["aruco_dictionary"])
    smoothers = {}
    missed = {}

    try:
        while True:
            frame = camera.read()
            h, w = frame.shape[:2]
            if (w, h) != calibrated_size:
                cv2.putText(frame, "WARNING: camera resolution differs from calibration",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 0, 255), 2)

            corners, ids, _ = detect_markers(frame, detector)
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                for marker_corners, marker_id in zip(corners, ids.flatten()):
                    marker_id = int(marker_id)
                    pose = estimate_pose(
                        marker_corners, settings["marker_size_m"],
                        camera_matrix, dist_coeffs
                    )
                    if pose is None:
                        continue
                    rvec, tvec = pose
                    smoother = smoothers.setdefault(
                        marker_id, PoseSmoother(settings["smoothing_alpha"])
                    )
                    rvec, tvec = smoother.update(rvec, tvec)
                    missed[marker_id] = 0

                    draw_axes(frame, rvec, tvec, camera_matrix,
                              dist_coeffs, settings["marker_size_m"])
                    exhibit = exhibits.get(str(marker_id))
                    if exhibit:
                        draw_information_panel(
                            frame, rvec, tvec, camera_matrix, dist_coeffs,
                            settings["marker_size_m"], exhibit
                        )
                    cv2.putText(frame, f"ID: {marker_id}  Z: {tvec[2,0]:.2f} m",
                                (10, 60 + 25 * (marker_id % 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 255, 255), 2)
            for marker_id in list(smoothers):
                if missed.get(marker_id, 0) > settings["lost_detection_grace_frames"]:
                    smoothers[marker_id].reset()
                missed[marker_id] = missed.get(marker_id, 0) + 1

            cv2.putText(frame, "Press q to quit", (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("AR Museum & Campus Exhibit Guide", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

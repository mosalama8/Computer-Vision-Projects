import cv2

def create_aruco_detector(dictionary_name="DICT_4X4_50"):
    aruco = cv2.aruco
    if not hasattr(aruco, dictionary_name):
        raise ValueError(f"Unknown ArUco dictionary: {dictionary_name}")
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dictionary_name))
    parameters = aruco.DetectorParameters()
    # Support both newer and older OpenCV contrib APIs.
    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(dictionary, parameters)
        return dictionary, detector
    return dictionary, (parameters,)

def detect_markers(frame, detector_bundle):
    dictionary, detector = detector_bundle
    if hasattr(detector, "detectMarkers"):
        corners, ids, rejected = detector.detectMarkers(frame)
    else:
        parameters = detector[0]
        corners, ids, rejected = cv2.aruco.detectMarkers(
            frame, dictionary, parameters=parameters
        )
    return corners, ids, rejected

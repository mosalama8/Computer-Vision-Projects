"""Create a SYNTHETIC demo photo + matching calibration so you can test the pipeline before shooting real photos.
The true object size is 120 x 80 mm (an ellipse), marker = 50 mm. This checks code only, not real accuracy."""
import os

import cv2

from sizer.calibration import save_calibration
from sizer.synthetic import identity_calibration, make_scene

os.makedirs("data/photos", exist_ok=True)
img, truth = make_scene()
cv2.imwrite("data/photos/synthetic_demo.png", img)
save_calibration(identity_calibration(), "calibration/demo_calibration.json")
print("Wrote data/photos/synthetic_demo.png and calibration/demo_calibration.json. Truth:", truth)
print("Run: python measure.py data/photos/synthetic_demo.png --calib calibration/demo_calibration.json --ref aruco --marker-mm 50")

# Produce Sizer — photogrammetric fruit & produce measurement

Estimate the real-world **length, width and area** of fruit/produce from a single photo using **classical computer vision** (no deep learning): one-time camera calibration, lens-distortion correction, a known-size reference on a flat surface, and colour-based segmentation.


![Example output](docs/images/strawberries_photo5_annotated.png)
*Example output (multi-object mode, ruler used for scale). Length = red line, width = cyan line. Scale taken from the 0 cm and 20 cm marks.*

## Features
- **Camera calibration** from chessboard photos (`calibrate.py`): saves `camera_calibration.json`, per-image errors, coverage check, undistortion preview. Handles mixed portrait/landscape photos and few images (`--normalize-orientation`, `--fix-k3`).
- **Two measurement modes**
  - **Single object + reference** (`measure.py`): ArUco marker (auto) or 4 clicked corners of a card/rectangle → planar homography, which also corrects camera tilt for objects on the table plane.
  - **Several objects + ruler** (`measure_multi.py`): two ruler marks give one scale for the image (assumes a near top-down view).
- **Segmentation:** background-colour distance + Otsu threshold (optional GrabCut).
- **Outputs:** annotated image, mask, JSON, CSV; clear errors for blur, darkness, missing reference, overlapping/cut-off objects, bad calibration.
- **Validation tools** (`evaluate.py`): bias, MAE, RMSE, SD, MAPE, Bland–Altman and scatter plots, optional IoU/Dice.
- **Tests:** synthetic scenes with known sizes (`python -m pytest -q`).

## Install (Windows PowerShell; Linux/macOS: use `source .venv/bin/activate`)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

## Quick start
```powershell
# 1. try it on a synthetic scene (checks the code only, not real accuracy)
python make_demo_scene.py
python measure.py data/photos/synthetic_demo.png --calib calibration/demo_calibration.json --ref aruco --marker-mm 50

# 2. real use: calibrate your camera once
python calibrate.py --images data/calibration_images --cols 9 --rows 6 --square-mm <measured size>

# 3a. one object next to a printed ArUco marker (python generate_marker.py --marker-mm 60)
python measure.py data/photos/date01.jpg --ref aruco --marker-mm <measured size>

# 3b. several objects with a ruler: pick two marks (e.g. 0 and 20 cm) in Paint, in ORIGINAL photo pixels
python measure_multi.py examples/strawberries/photo5.jpeg --scale-points 762,1148,786,220 --scale-mm 200
```
`calibration/camera_calibration.json` in this repo belongs to the author's phone camera. **Replace it with your own calibration** — it is meaningless for other cameras. The strawberry example works with it only because the example photos come from that camera.

Full instructions, equations, validation procedure, Windows troubleshooting and a 4-week schedule: **[docs/PLAN.md](docs/PLAN.md)**.

## Validate (what turns a prototype into a result)
1. Measure each item 3× with a caliper; fill `data/ground_truth.csv` (template: `data/ground_truth_template.csv`; multi-object: `data/ground_truth_multi_template.csv`).
2. `python evaluate.py` (or `--results outputs/results_multi.csv --truth data/ground_truth_multi.csv`).
3. Report only the statistics you measured, with n and the setup (camera, distance, light, surface).

## Project layout
```
calibrate.py  generate_marker.py  measure.py  measure_multi.py  evaluate.py  make_demo_scene.py
sizer/        calibration, reference, segmentation, measure, multi, visualize, pipeline, synthetic, ...
tests/        automated tests (synthetic ground truth)
docs/         PLAN.md (design, equations, validation, schedule), images/
examples/     strawberry photos used in the README example
data/ outputs/  your local photos, ground truth and results (git-ignored)
```

## License
MIT — edit the copyright holder in `LICENSE`.

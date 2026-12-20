# Computer Vision Projects

## Contents
- [Tier 1 — Foundational (Weeks 1–6 tools)](#tier-1--foundational-weeks-16-tools)
  - [1. Automatic Document & ID Scanner](#1-automatic-document--id-scanner--document-scanner)
  - [2. Ring-Road Lane & Vehicle-Edge Detector](#2-ring-road-lane--vehicle-edge-detector--lane-detector-mainzip)
  - [3. Landmark & Campus Panorama Stitcher](#3-landmark--campus-panorama-stitcher--panorama-stitcher)
  - [4. Egyptian Currency Coin Counter & Sorter](#4-egyptian-currency-coin-counter--sorter--egyptian-coin-counter)
  - [5. Automated Bubble-Sheet Exam Grader](#5-automated-bubble-sheet-exam-grader--automated-bubble-sheet-exam-grader)
  <!-- Project 6: Sports Court Line Detector & Top-Down Tactical View -->
- [Tier 2 — Intermediate (adds Weeks 8–10 tools)](#tier-2--intermediate-adds-weeks-810-tools)
  - [7. Smart Parking Occupancy Counter (ParkSense)](#7-smart-parking-occupancy-counter-parksense--smart-parking-counter)
  - [8. Photogrammetric Fruit & Produce Sizer](#8-photogrammetric-fruit--produce-sizer--produce-sizer)
  <!-- Project 9: Pilgrim ID & Luggage-Tag Rectifier -->
  <!-- Project 10: Multi-Exposure HDR Fusion for Harsh Desert Lighting -->
  <!-- Project 11: Build-Your-Own-ISP Demo -->
  - [12. AR Museum & Campus Exhibit Guide](#12-ar-museum--campus-exhibit-guide--ar-museum-campus-guide)
- [Tier 3 — Advanced (adds Weeks 11–14 learned methods)](#tier-3--advanced-adds-weeks-1114-learned-methods)
  - [13. Egyptian Crop Leaf-Disease Classifier](#13-egyptian-crop-leaf-disease-classifier--egyptian-crop-disease-classifier)
  - [14. Arabic OCR Character/Word Classifier](#14-arabic-ocr-characterword-classifier--arabic-ocr-character-word-classifier)
  <!-- Project 15: Deepfake / Face-Swap Frame Detector -->
  <!-- Project 16: Cairo Junction Vehicle Counter & Classifier -->
  <!-- Project 17: Hajj/Umrah Crowd Density Estimator -->
- [Getting started](#getting-started-any-project)
- [Adding a new project](#adding-a-new-project)

## Projects at a glance

**Tier 1 — Foundational (Weeks 1–6 tools)**

| # | Project | Folder | What it does | Core approach | Status | Evidence so far |
|--:|---|---|---|---|---|---|
| 1 | [Automatic Document & ID Scanner](Document%20Scanner/) | `Document Scanner/` | Turns an angled phone photo of a page or ID into a flat scan (optional PDF/OCR) | Canny edges, contours, 4-corner homography, adaptive enhancement | **Done** | Synthetic benchmark (67 of 100 correct, 0 of 25 on light desks); real-photo table pending |
| 2 | [Ring-Road Lane & Vehicle-Edge Detector](lane-detector-main.zip) | `lane-detector-main.zip` | Finds lane lines in dashcam video and warns on lane departure | Canny, trapezoid ROI, bright-marking filter, Hough, smoothing | **Done** | Synthetic road sequences; real-footage table pending |
| 3 | [Landmark & Campus Panorama Stitcher](panorama-stitcher/) | `panorama-stitcher/` | Stitches overlapping photos (any order) into a panorama | SIFT/ORB, own DLT + RANSAC homography, inverse warping, gain compensation, multi-band blending | **Done** | Synthetic panoramas with exact ground truth; real-photo table pending |
| 4 | [Egyptian Currency Coin Counter & Sorter](egyptian-coin-counter/) | `egyptian-coin-counter/` | Detects, classifies and totals coins in an overhead photo | `HoughCircles`, reference-object scale, diameter binning | **Done** | 84 synthetic tests; one real ruler photo shown, explicitly not an accuracy test |
| 5 | [Automated Bubble-Sheet Exam Grader](Automated%20Bubble-Sheet%20Exam%20Grader/) | `Automated Bubble-Sheet Exam Grader/` | Grades multiple-choice sheets from phone photos, with a review queue and item analysis | Corner-marker homography, adaptive threshold, fill ratio per bubble, answer key | **In progress** | Synthetic benchmark only (0 silent errors on 4,440 simulated questions); no real sheets yet |
<!-- Project 6 (Sports Court Line Detector & Top-Down Tactical View): copy a row above, fill in the columns -->

**Tier 2 — Intermediate (adds Weeks 8–10 tools)**

| # | Project | Folder | What it does | Core approach | Status | Evidence so far |
|--:|---|---|---|---|---|---|
| 7 | [Smart Parking Occupancy Counter (ParkSense)](smart-parking-counter/) | `smart-parking-counter/` | Marks each parking bay occupied / free / uncertain on a live dashboard | Canny edge density, empty-lot baseline, MOG2, FastAPI + browser UI, SQLite log | **Done** | Unit and API tests; no real-world accuracy claim until evaluated on labelled data |
| 8 | [Photogrammetric Fruit & Produce Sizer](Produce%20Sizer/) | `Produce Sizer/` | Measures length, width and area of fruit from a photo | Camera calibration, homography from an ArUco marker or a ruler, colour-distance + Otsu segmentation | **Done** | Synthetic tests only; not validated against caliper measurements |
<!-- Project 9 (Pilgrim ID & Luggage-Tag Rectifier): copy a row above, fill in the columns -->
<!-- Project 10 (Multi-Exposure HDR Fusion for Harsh Desert Lighting): copy a row above, fill in the columns -->
<!-- Project 11 (Build-Your-Own-ISP Demo): copy a row above, fill in the columns -->
| 12 | [AR Museum & Campus Exhibit Guide](AR-Museum-Campus-Guide/) | `AR-Museum-Campus-Guide/` | Overlays exhibit information on a printed ArUco marker in a live camera view | Camera calibration, ArUco detection, solvePnP pose, pose smoothing | **In progress** | No recorded test results yet |

**Tier 3 — Advanced (adds Weeks 11–14 learned methods)**

| # | Project | Folder | What it does | Core approach | Status | Evidence so far |
|--:|---|---|---|---|---|---|
| 13 | [Egyptian Crop Leaf-Disease Classifier](Egyptian-Crop-Disease-Classifier/) | `Egyptian-Crop-Disease-Classifier/` | Classifies tomato leaf conditions; compares classical ML with deep learning | HSV + LBP features with kNN vs ResNet18 transfer learning, Streamlit app | **Done** | Preliminary pipeline check on 4 images per class; results are not meaningful yet |
| 14 | [Arabic OCR Character/Word Classifier](Arabic%20OCR%20Character%20Word%20Classifier/) | `Arabic OCR Character Word Classifier/` | Classifies handwritten Arabic letters and reads separated-letter words right to left | Sauvola binarisation, deskew, connected components, HOG+SVM baseline vs transfer-learned CNN | **In progress** | No metrics recorded for the PyTorch code yet; notebook results are from a separate implementation |
<!-- Project 15 (Deepfake / Face-Swap Frame Detector): copy a row above, fill in the columns -->
<!-- Project 16 (Cairo Junction Vehicle Counter & Classifier): copy a row above, fill in the columns -->
<!-- Project 17 (Hajj/Umrah Crowd Density Estimator): copy a row above, fill in the columns -->
| 18 | Medical Imaging Screening Classifier | — | Classifies medical images (e.g. retinal photos, chest X-rays) as normal/abnormal | Transfer-learned CNN, confusion matrix, precision/recall | **In progress** | Not started in this repo |

Catalog numbers without a row (6, 9, 10, 11, 15, 16, 17) are projects that have not been started in this repository.

## Getting started (any project)

Every project has its own dependencies, so use one virtual environment per project and run commands **from inside that project's folder**.

```powershell
cd "Document Scanner"            # or any project folder
python -m venv .venv
.venv\Scripts\Activate.ps1       # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q              # run that project's tests
```

| Project | Python | Notes |
|---|---|---|
| Document Scanner | not stated | optional OCR needs `pytesseract`, `pypdf` and the Tesseract program |
| Lane Detector | not stated | unzip `lane-detector-main.zip` first |
| Panorama Stitcher | not stated | NumPy + OpenCV only |
| Coin Counter | 3.10+ recommended | `requirements-dev.txt` for tests; Streamlit UI |
| Bubble-Sheet Grader | not stated | `requirements-dev.txt`; Streamlit dashboard |
| ParkSense | 3.11+ | FastAPI + OpenCV headless |
| Produce Sizer | 3.10–3.12 | `opencv-python` (needs the GUI build for click-to-select) |
| AR Museum Guide | not stated | needs `opencv-contrib-python`, a webcam, a printed marker and a calibration file |
| Crop Classifier | not stated | installs PyTorch, which is large |
| Arabic OCR | not stated | installs PyTorch; datasets are not included |

---

## Tier 1 — Foundational (Weeks 1–6 tools)

### 1. Automatic Document & ID Scanner — `Document Scanner/`

<p align="center">
  <img src="Document%20Scanner/results/real_docs/WhatsApp%20Image%202026-12-05%20at%2014.23.42%20%286%29_debug.jpg" width="85%" alt="Document Scanner: detected corners (left) and rectified scan (right)">
  <img src="Document%20Scanner/results/real_docs/WhatsApp%20Image%202026-12-05%20at%2014.23.41%20%281%29_debug.jpg" width="85%" alt="Document Scanner: enhanced output">
</p>

*Pipeline demo on phone photos of documents: detected page corners (left of each panel) and the rectified, enhanced scan (right).*

Flattens an angled photo of a page or ID card into a clean "scanned" image using only classical CV, with batch mode and PDF export.

Pipeline: Canny edges (gray + colour channels) → contours → 4 page corners → homography → `warpPerspective` → enhancement (`color`, `gray`, `bw`, `magic`).

```bash
python main.py <folder-or-image> --debug         # batch scan, save detection|scan panels
python main.py photo.jpg --mode bw               # black & white
python main.py cards/ --id --pdf cards.pdf       # ID cards at 85.6x54 mm ratio -> PDF
python main.py <folder> --manual                 # click the 4 corners when auto-detect fails
python evaluate.py <benchmark-folder>            # accuracy vs ground-truth corners
```

| File / folder | Purpose |
|---|---|
| `main.py` | Command-line interface |
| `src/scanner.py` | Detection, homography, enhancement and PDF export |
| `evaluate.py` | Corner-detection accuracy on synthetic benchmarks, grouped by background type |
| `tests/test_scanner.py` | Corner ordering, warp correctness, detection vs ground truth, ID ratio, no-page case |
| `data/real_photos/` | Sample phone photos |
| `results/` | Scans, debug panels and `report.csv` (strategy used per image) |

**Known limits:** a white page on a light desk is not detected (use `--manual`); strong shadow bands can shift a corner; curled pages are not flattened.

### 2. Ring-Road Lane & Vehicle-Edge Detector — `lane-detector-main.zip`

<p align="center">
  <img src="assets/lane-detector/demo_real_ok_1.jpg" width="32%" alt="Lane detector: success on real dashcam footage">
  <img src="assets/lane-detector/demo_real_ok_2.jpg" width="32%" alt="Lane detector: second success">
  <img src="assets/lane-detector/demo_real_fail_1.jpg" width="32%" alt="Lane detector: failure case">
</p>

*Real dashcam footage (third-party clip). Left and centre: lane boundaries found on road paint. Right: a failure case where the lane polygon lands on plain asphalt and raises a false warning.*

Explainable lane-marking detector for dashcam video with a lane-departure warning. *The project is stored as a zip; unzip it before use.*

Pipeline: grayscale (+CLAHE) → blur → Canny → trapezoid ROI → bright-marking filter (rejects tree shadows) → `HoughLinesP` → slope split → ego-lane selection → weighted line fit → temporal smoothing → lane-centre offset → warning.

```bash
unzip lane-detector-main.zip && cd lane-detector-main
pip install -r requirements.txt
python main.py data/day.mp4                 # annotated video + per-frame CSV in results/
python main.py my_drive.mp4 --clahe --show  # dark footage, live preview
python evaluate.py                          # synthetic-sequence evaluation
```

| File | Purpose |
|---|---|
| `main.py` | CLI: video or image in, annotated video and CSV log out |
| `evaluate.py` | Accuracy on synthetic road sequences (day, shadow, night, faded) |
| `src/lane_detector.py` | The detector: config, pipeline, drawing |
| `src/synthetic.py` | Synthetic road generator with exact ground truth |
| `tests/test_lane_detector.py` | pytest suite |
| `data/day.mp4`, `data/night.mp4` | Sample dashcam clips (third-party footage) |
| `results/demo_real_*.jpg` | Two successes and one failure on real footage |

### 3. Landmark & Campus Panorama Stitcher — `panorama-stitcher/`

<p align="center">
  <img src="panorama-stitcher/results/demo_tiles_panorama.png" width="85%" alt="Panorama Stitcher: stitched result">
</p>

*Stitched result.*

<p align="center">
  <img src="panorama-stitcher/data/photos/tile_1.png" width="18%" alt="Input tile 1">
  <img src="panorama-stitcher/data/photos/tile_2.png" width="18%" alt="Input tile 2">
  <img src="panorama-stitcher/data/photos/tile_3.png" width="18%" alt="Input tile 3">
  <img src="panorama-stitcher/data/photos/tile_4.png" width="18%" alt="Input tile 4">
  <img src="panorama-stitcher/data/photos/tile_5.png" width="18%" alt="Input tile 5">
</p>

*Inputs: five shuffled tiles with 40% overlap, cut from one source photo (a demo, not a multi-shot panorama). The order is recovered automatically.*

Stitches overlapping photos given **in any order**. Homography estimation (normalised DLT + RANSAC), inverse warping, gain compensation and blending are written from scratch with NumPy; OpenCV is used only for features, matching and I/O.

```bash
python main.py my_photos/                          # all images in a folder
python main.py a.jpg b.jpg c.jpg -o pano.jpg
python main.py my_photos/ --method orb --blend feather --no-gain
python data/make_samples.py                        # 5 shuffled synthetic photos
python evaluate.py                                 # alignment error vs ground truth
```

| File | Purpose |
|---|---|
| `main.py` | CLI |
| `evaluate.py` | Evaluation on synthetic panoramas (alignment error, photometric MAE, overlap sweep) |
| `src/features.py` | SIFT/ORB detection and Lowe-ratio matching |
| `src/homography.py` | DLT + RANSAC from scratch |
| `src/warp.py` | Inverse warping (no holes) |
| `src/blend.py` | Gain compensation, feather and multi-band blending |
| `src/stitcher.py` | N-image stitching with automatic order recovery (maximum spanning tree) |
| `src/synthetic.py` | Synthetic panorama generator with exact ground truth |
| `data/make_samples.py`, `data/photos/` | Sample generator and tile images |
| `tests/test_stitcher.py` | pytest suite |

### 4. Egyptian Currency Coin Counter & Sorter — `egyptian-coin-counter/`

<p align="center">
  <img src="egyptian-coin-counter/docs/demo_synthetic_annotated.png" width="48%" alt="Coin Counter: synthetic demo">
  <img src="egyptian-coin-counter/docs/my_photo_annotated.png" width="25%" alt="Coin Counter: real ruler photo">
</p>

*Left: synthetic demo (not real coins). Right: a real ruler photo. This is not an accuracy test, because the coin sizes in that config were measured from the same photo.*

Detects, classifies and totals coins from an overhead photo. No neural network and no training data: you measure your own coins once.

Pipeline: validate → preprocess → `HoughCircles` → edge-fit radius refinement → reference-object calibration (`ruler`, `rectangle`, `circle`, `manual`) → diameter binning → counts, subtotals, total. Unclassified coins are never silently added to the total.

```bash
python scripts/make_demo_image.py
python -m coincounter.cli samples/demo_synthetic.png --config config/demo.yaml
python -m coincounter.cli data/validation/ruler_photo_1.jpg --config config/my_coins.yaml
streamlit run app/streamlit_app.py
pip install -r requirements-dev.txt && pytest
```

| Folder / file | Purpose |
|---|---|
| `coincounter/` | Package: `detect`, `calibration`, `classify`, `appearance`, `preprocess`, `pipeline`, `summary`, `annotate`, `config`, `imageio`, `models`, `synthetic`, `cli` |
| `app/streamlit_app.py` | Web UI: upload, per-coin table, totals, downloads |
| `config/` | `default.yaml` (no denominations on purpose), `demo.yaml`, `my_coins.yaml` |
| `scripts/` | `calibrate_denominations.py`, `validate.py`, `make_demo_image.py` |
| `tests/` | 84 tests on synthetic data |
| `data/validation/` | Ground-truth CSV and a real ruler photo |
| `docs/`, `samples/`, `outputs/` | Example images and generated results |

### 5. Automated Bubble-Sheet Exam Grader — `Automated Bubble-Sheet Exam Grader/`

<p align="center">
  <img src="Automated%20Bubble-Sheet%20Exam%20Grader/docs/sheet_template.png" width="24%" alt="Bubble sheet: printable template">
  <img src="Automated%20Bubble-Sheet%20Exam%20Grader/docs/example_photo_synthetic.jpg" width="24%" alt="Bubble sheet: simulated phone photo">
  <img src="Automated%20Bubble-Sheet%20Exam%20Grader/docs/example_annotated_synthetic.png" width="30%" alt="Bubble sheet: annotated grading result">
</p>

*Printable answer sheet (left), a simulated phone photo (centre) and the graded, annotated result (right). All three are synthetic, not real exam data.*

<p align="center">
  <img src="Automated%20Bubble-Sheet%20Exam%20Grader/docs/dashboard.png" width="85%" alt="Bubble-sheet grader Streamlit dashboard">
</p>

*Streamlit dashboard: grade, review flagged sheets, and item analysis.*

Grades multiple-choice bubble sheets from **phone photos**. A self-designed printable sheet carries four corner markers; the photo is rectified with a homography, bubbles are located and their fill ratio measured, answers are compared with a key, and per-student scores plus item analysis (facility, discrimination, KR-20) are reported. Sheets with multiple or ambiguous marks go to a **review queue instead of being silently mis-graded**.

```bash
pip install -r requirements-dev.txt
python -m bubblegrader template --out my_sheet                     # printable sheet (PNG + PDF)
python scripts/make_demo.py --out samples/synthetic                # synthetic demo sheets
python -m bubblegrader grade samples/synthetic --key samples/synthetic/answer_key.csv --out output
python -m bubblegrader grade photos/ --key my_key.csv --out output
streamlit run app/streamlit_app.py                                 # dashboard
python -m pytest                                                   # 59 tests
```

| File / folder | Purpose |
|---|---|
| `bubblegrader/rectify.py` | Finds the four corner markers and warps the photo to an upright page |
| `bubblegrader/bubbles.py` | Detects printed bubbles, snaps them to the layout, measures fill ratios |
| `bubblegrader/grade.py` | Decision rules (answered / blank / multiple / ambiguous), scoring, student ID, overrides |
| `bubblegrader/analysis.py` | Item analysis and exam statistics |
| `bubblegrader/layout.py`, `template.py`, `config.py` | Sheet geometry in millimetres, template rendering, configuration |
| `bubblegrader/key.py`, `overrides.py`, `reports.py`, `annotate.py` | Answer key, manual corrections, CSV/JSON reports, annotated images |
| `bubblegrader/pipeline.py`, `cli.py`, `imageio.py`, `models.py` | Single-sheet and batch grading, command line, helpers |
| `bubblegrader/synthetic.py` | Synthetic filled sheets and simulated phone photos |
| `app/streamlit_app.py` | Dashboard with Grade, Review and Item analysis tabs |
| `scripts/` | `make_demo.py`, `evaluate.py` (reports silent errors), `synthetic_benchmark.py` |
| `config/default.yaml`, `samples/` | Defaults, example answer key and overrides |
| `tests/` | pytest suite (decision rules, rectification, CLI, item analysis, overrides) |
| `docs/` | README images (synthetic) |

**Status:** in progress. The only evidence so far is a synthetic benchmark (3 difficulty levels, 40 sheets each) with zero silent errors on 4,440 simulated questions; on the hard level 9 of 40 photos could not be registered and were reported as failures. This says nothing about real pencil marks, paper or phone cameras, so test on real printed sheets next.

<!-- Project 6: Sports Court Line Detector & Top-Down Tactical View — paste a project section here (see "Adding a new project") -->

---

## Tier 2 — Intermediate (adds Weeks 8–10 tools)

### 7. Smart Parking Occupancy Counter (ParkSense) — `smart-parking-counter/`

<p align="center">
  <img src="smart-parking-counter/docs/images/live-dashboard.webp" width="48%" alt="ParkSense live dashboard">
  <img src="smart-parking-counter/docs/images/public-dataset-gallery.webp" width="48%" alt="ParkSense public dataset browser">
</p>

*Live dashboard with colour-coded bays (left) and the PKLot dataset browser (right). Screenshots show the interface and workflow, not measured accuracy.*

A local parking-bay occupancy counter. Draw polygon regions over each bay and the dashboard classifies each as `occupied`, `free` or `uncertain` with confidence and evidence. State changes are logged to SQLite, charted over the day and exportable as CSV.

Detection combines Canny edge density, an optional empty-lot baseline difference and an OpenCV MOG2 foreground boost, with temporal smoothing for video and stability checks for camera shake and blur.

```powershell
pip install -r requirements.txt
Copy-Item configs/cameras.example.yaml configs/cameras.yaml
python -m parksense check          # validate config, media, ROIs
python -m parksense serve          # open http://127.0.0.1:8000/
pip install -r requirements-dev.txt && pytest
```

| Folder / file | Purpose |
|---|---|
| `parksense/api.py` | FastAPI application and JSON API |
| `parksense/detector.py` | Explainable per-bay occupancy detection |
| `parksense/runtime.py` | Camera worker thread and manager |
| `parksense/sources.py` | Still-image and video frame sources |
| `parksense/config.py`, `geometry.py` | Config models and polygon helpers |
| `parksense/storage.py` | SQLite samples, events, trends, CSV export |
| `parksense/annotate.py` | Bay overlays and heads-up display |
| `parksense/evaluation.py`, `labeling.py` | Offline evaluation and label-template helpers |
| `parksense/cli.py`, `__main__.py`, `io_utils.py` | Entry points and file helpers |
| `parksense/web/` | Browser UI (plain HTML/CSS/JS, no build step) |
| `configs/` | `cameras.example.yaml` template |
| `docs/` | `ARCHITECTURE`, `CALIBRATION`, `EVALUATION`, `LIMITATIONS`, `TROUBLESHOOTING`, `ADDING_CAMERAS` |
| `tests/` | API, config, detector, evaluation, geometry, labeling, metrics, smoothing, sources, storage, dataset tests |

No parking-lot images are bundled; the Dataset tab streams PKLot images from Hugging Face on demand.

### 8. Photogrammetric Fruit & Produce Sizer — `Produce Sizer/`

<p align="center">
  <img src="Produce%20Sizer/docs/images/strawberries_photo5_annotated.png" width="48%" alt="Produce Sizer: strawberries measured in photo 5">
  <img src="Produce%20Sizer/docs/images/strawberries_photo3_annotated.png" width="48%" alt="Produce Sizer: strawberries measured in photo 3">
</p>

*Multi-object mode on two photos, with the ruler giving the scale. Red = length, cyan = width. The numbers are estimates and have not been validated against caliper measurements.*

Estimates the real-world size of fruit from a photo taken with a calibrated camera and a reference of known size on a flat surface.

- **Single object + reference:** ArUco marker (automatic) or four clicked corners of a card give a planar homography that also corrects camera tilt on the table plane.
- **Several objects + ruler:** two ruler marks give one scale for the image (assumes a near top-down view).
- **Outputs:** annotated image, mask, JSON and CSV, plus clear errors for blur, darkness, a missing reference, overlapping or cut-off objects, and bad calibration.

```powershell
python calibrate.py --images data/calibration_images --cols 9 --rows 6 --square-mm <measured>
python measure.py data/photos/date01.jpg --ref aruco --marker-mm <measured>
python measure_multi.py examples/strawberries/photo5.jpeg --scale-points 762,1148,786,220 --scale-mm 200
python evaluate.py        # compare against caliper ground truth
```

| File | Purpose |
|---|---|
| `calibrate.py` | One-time chessboard calibration; saves `calibration/camera_calibration.json` and a preview |
| `generate_marker.py` | Makes a printable ArUco reference marker |
| `measure.py` | Main CLI for one object per photo |
| `measure_multi.py` | CLI for several objects per photo using a ruler for scale |
| `evaluate.py` | Bias, MAE, RMSE, SD, MAPE, Bland–Altman and scatter plots, optional IoU/Dice |
| `make_demo_scene.py` | Synthetic photo + calibration to test the install |
| `sizer/` | `calibration`, `reference`, `segmentation`, `measure`, `multi`, `visualize`, `pipeline`, `config`, `errors`, `io_utils`, `synthetic` |
| `tests/test_pipeline.py` | Automated tests on synthetic scenes with known sizes |
| `docs/PLAN.md` | Design, equations, validation procedure, Windows steps, 4-week schedule |
| `examples/strawberries/` | Two example photos used in the README |
| `calibration/camera_calibration.json` | Calibration of the author's phone camera (replace with your own) |

Full documentation: [`Produce Sizer/README.md`](Produce%20Sizer/README.md).

<!-- Project 9: Pilgrim ID & Luggage-Tag Rectifier — paste a project section here (see "Adding a new project") -->

<!-- Project 10: Multi-Exposure HDR Fusion for Harsh Desert Lighting — paste a project section here (see "Adding a new project") -->

<!-- Project 11: Build-Your-Own-ISP Demo — paste a project section here (see "Adding a new project") -->

### 12. AR Museum & Campus Exhibit Guide — `AR-Museum-Campus-Guide/`

<p align="center">
  <img src="AR-Museum-Campus-Guide/markers/generated/aruco_0.png" width="22%" alt="Generated ArUco marker, id 0">
</p>

*The generated ArUco marker (DICT_4X4_50, id 0) that the guide tracks. There are no demo screenshots or recorded test results yet.*

A marker-based augmented-reality prototype. It detects a known planar **ArUco marker** in a live camera feed, estimates its 3D pose with a calibrated camera, and anchors an exhibit information panel and coordinate axes to the marker, with smoothing to reduce jitter. Exhibit text is mapped to marker IDs in a JSON file.

```bash
pip install -r requirements.txt                    # needs opencv-contrib-python
python scripts/generate_marker.py --id 0           # -> markers/generated/aruco_0.png (print it at 10 cm)
python scripts/calibrate_camera.py --help          # calibrate with a 9x6 checkerboard, 25 mm squares
python -m app.main                                 # live AR window, press q to quit
python -m pytest
```

| File / folder | Purpose |
|---|---|
| `app/main.py` | Entry point for the live AR application |
| `app/camera.py` | Camera capture |
| `app/detector.py` | ArUco marker detection |
| `app/calibration.py` | Loads and validates the calibration file |
| `app/pose_estimation.py` | Marker pose (rotation and translation) from the calibrated camera |
| `app/overlay.py` | Draws the axes and exhibit information panel |
| `app/tracking.py` | Pose smoothing and a short grace period after the marker is lost |
| `app/common.py` | Shared helpers |
| `scripts/` | `generate_marker.py`, `calibrate_camera.py` |
| `config/settings.json`, `exhibits.json` | Camera, marker and smoothing settings; exhibit content by marker ID |
| `markers/`, `calibration/` | Generated and printed markers; where the calibration file is saved |
| `docs/` | `methodology.md`, `testing.md` (results log), `README_NOTES.md` (data collection notes) |
| `tests/test_pose.py` | Pose-estimation test |

**Status:** in progress. The code and documentation are in place, but no calibration file is included and the test log in `docs/testing.md` is still empty, so no detection rate, frame rate or pose accuracy has been recorded yet.

---

## Tier 3 — Advanced (adds Weeks 11–14 learned methods)

### 13. Egyptian Crop Leaf-Disease Classifier — `Egyptian-Crop-Disease-Classifier/`

<p align="center">
  <img src="Egyptian-Crop-Disease-Classifier/docs/images/dashboard.webp" width="48%" alt="Crop classifier Streamlit dashboard">
  <img src="Egyptian-Crop-Disease-Classifier/results/model_comparison.png" width="40%" alt="kNN vs ResNet18 held-out accuracy">
</p>

*Streamlit dashboard (left). Held-out accuracy of kNN vs ResNet18 (right) from a four-images-per-class smoke test; it shows the pipeline runs and does not show which method is better.*

Compares a classical pipeline (HSV colour + Local Binary Patterns + kNN) with transfer learning (pretrained ResNet18) on tomato leaf conditions, with a Streamlit app for uploading a leaf and viewing the top predictions.

```bash
python scripts/inspect_dataset.py --data_dir data/raw
python scripts/create_splits.py --data_dir data/raw --output_dir data/splits
python scripts/train_knn.py
python scripts/train_cnn.py --epochs 8
python scripts/evaluate_models.py
python -m streamlit run app/app.py
```

| Folder / file | Purpose |
|---|---|
| `scripts/` | `inspect_dataset`, `create_splits`, `train_knn`, `train_cnn`, `evaluate_models`, `predict_image` |
| `src/features.py` | HSV and LBP feature extraction |
| `src/cnn_utils.py`, `src/common.py` | ResNet18 helpers and shared utilities |
| `app/app.py` | Streamlit dashboard |
| `configs/` | `config.yaml`, `label_mapping.json` |
| `data/raw/`, `data/splits/` | Small sample images (4 per class) and train/val/test CSVs |
| `models/` | Saved kNN pipeline and feature config |
| `results/` | Confusion matrices, model comparison, `test_metrics.json` |
| `DATA_SOURCES.md` | Dataset attribution |

**Important:** the stored results come from a four-images-per-class smoke test (accuracy 0.00 for kNN and 0.25 for ResNet18). They show the pipeline runs and say nothing about which method is better. A larger dataset is needed first.

### 14. Arabic OCR Character/Word Classifier — `Arabic OCR Character Word Classifier/`

<p align="center">
  <img src="Arabic%20OCR%20Character%20Word%20Classifier/assets/handwritten_character_samples.png" width="27%" alt="Arabic handwritten character samples (AHCD and Hijja2)">
  <img src="Arabic%20OCR%20Character%20Word%20Classifier/assets/ahcd_cnn_accuracy.png" width="32%" alt="AHCD CNN accuracy curves">
  <img src="Arabic%20OCR%20Character%20Word%20Classifier/assets/hijja2_cnn_accuracy.png" width="32%" alt="Hijja2 CNN accuracy curves">
</p>

*Dataset samples and training curves from the separate TensorFlow/Keras notebook. They are not outputs of the PyTorch code in this folder, and the plotted validation set is the test split.*

A document-AI pipeline for Arabic handwriting: classical preprocessing and Arabic-aware segmentation (binarisation, deskew, connected components with dots attached to their letters) feeding a **transfer-learned CNN** that classifies each letter, chained into a **right-to-left word reader** scored at word level (CER, WER, exact match). Includes a classical HOG + SVM baseline and a comparison of small CNN, ResNet-18 (scratch / frozen / fine-tuned) and MobileNetV3, with dot-aware error analysis.

```powershell
pip install -r requirements.txt                       # install PyTorch from pytorch.org first if you have a GPU
python -m pytest -q
python train.py --selftest                            # quick check of every model on random data
python inspect_data.py --data C:\datasets\ahcd --format ahcd-csv
python baseline.py --data C:\datasets\ahcd --format ahcd-csv
python train.py --data C:\datasets\ahcd --model resnet18 --mode finetune
python make_samples.py photos\page1.jpg --out data\mine --writer <name>      # test on your own handwriting
python read_text.py data\words --checkpoint runs\resnet18_finetune\model.pt --labels data\words\words.csv
```

| File / folder | Purpose |
|---|---|
| `train.py` | Trains a character classifier (`--selftest` for a quick check) |
| `baseline.py`, `src/baseline.py` | Classical HOG + RBF-SVM baseline |
| `evaluate.py` | Evaluates a model on a labelled test set or on your own samples |
| `inspect_data.py` | Dataset check before training (orientation, class order, glyphs as text art) |
| `make_samples.py` | Turns photos of your handwriting into a labelled test set |
| `read_text.py` | Photo to text, with CER / WER / exact match |
| `src/preprocess.py`, `src/segment.py`, `src/reader.py` | Binarise and deskew, segment letters (dots attached, right-to-left, words), page reader |
| `src/data.py`, `src/models.py`, `src/augment.py`, `src/infer.py` | Dataset loaders, models, augmentation (no flips), inference wrapper |
| `src/metrics.py`, `src/report.py`, `src/labels.py` | Metrics, reports, class names and dot families |
| `tests/test_logic.py` | Logic tests (21 passing at preparation time) |
| `assets/` | README images from the separate TensorFlow/Keras notebook |

**Status:** in progress. The PyTorch models in this folder have no recorded training metrics yet. The only numbers in its README come from a separate TensorFlow/Keras notebook (kNN 51.32% and CNN 92.32% on AHCD, CNN 84.84% on Hijja2, with the test split used as `validation_data`) and must not be quoted as results of this code.

<!-- Project 15: Deepfake / Face-Swap Frame Detector — paste a project section here (see "Adding a new project") -->

<!-- Project 16: Cairo Junction Vehicle Counter & Classifier — paste a project section here (see "Adding a new project") -->

<!-- Project 17: Hajj/Umrah Crowd Density Estimator — paste a project section here (see "Adding a new project") -->

### 18. Medical Imaging Screening Classifier

*In progress — the project folder has not been added to this repository yet.*

---

## Conventions used across projects
- **Synthetic data with known ground truth** is used for testing and evaluation wherever real labels do not exist.
- **Failure is reported, not hidden:** tools prefer a clear "not found" or "uncertain" over a confident wrong answer.
- **Assumed numbers are labelled as assumptions**, and thresholds in config files are heuristics to tune on your own data.
- Several READMEs contain `TODO` tables for real-photo results; they are placeholders until measured.

## Adding a new project

1. Put the project in its own top-level folder with its own `README.md`, `requirements.txt` and tests.
2. Save its README images in the project's own `docs/images/` folder. If the project is a zip or has no image folder, copy resized images (about 960 px wide) into `assets/<project-slug>/` at the repo root.
3. Add a row to the right tier table (the commented placeholders mark the spots), a link in **Contents**, and a section copied from the template below, placed at the matching `Project N` comment in its tier.
4. Add its generated or local-only files (databases, outputs, personal data) to the root `.gitignore`.

Template (copy, then edit):

````markdown
### 6. Project Name — `folder-name/`

<p align="center">
  <img src="folder-name/docs/images/example.png" width="48%" alt="Describe the image">
  <img src="folder-name/docs/images/example2.png" width="48%" alt="Describe the image">
</p>

*Caption: what the images show, and whether they are measured results or only illustrations.*

One or two sentences on what it does and how.

```bash
# 3-5 commands to install and run it
```

| File / folder | Purpose |
|---|---|
| `main.py` | ... |

**Status:** done / in progress, and what has (not) been validated.
````

Image tips: use relative paths, URL-encode spaces as `%20` (and brackets as `%28`/`%29`), keep each image under about 1 MB, and write captions that say whether a picture is a real result, a synthetic demo or only a screenshot.

## License
Licensing is per project: check the `LICENSE` file inside each project folder (and the project README) before reuse.

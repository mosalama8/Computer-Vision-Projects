# Photogrammetric Fruit & Produce Sizer — 4-Week Plan (Tier 2, solo)

Legend: **[MVP]** required · **[OPT]** optional · **[STRETCH]** only after MVP is validated · **[ASSUMPTION]** you must confirm · **[MEASURE]** a number you must measure or choose yourself.
No accuracy figure appears in this document. Every threshold in `sizer/config.py` is a heuristic default to tune on your own photos.

---

## 1. System design

### 1.1 Workflow

```
 ONCE:  chessboard photos ──► calibrate.py ──► calibration/camera_calibration.json (K, distortion)
 EACH PHOTO:
   photo ─► checks (size, blur, light) ─► undistort ─► find reference (ArUco or 4 clicks)
         ─► homography H (pixels → mm on table plane) ─► segment produce (mask)
         ─► outline → mm via H ─► length / width / area ─► annotated image + JSON + CSV row
 VALIDATE: measure.py results  vs  ruler/caliper values ─► evaluate.py ─► tables + plots
```

### 1.2 Key design decisions

| Decision | Choice | Why |
|---|---|---|
| Reference | **Printed ArUco marker** (auto-detected); fallback = click 4 corners of a card/ruler-rectangle | Sub-pixel corners, no manual error; the card fallback satisfies "ruler/reference card" |
| Pixel→mm | **Planar homography** from the 4 reference corners | Handles camera tilt for anything lying *on the table plane*; no need to know camera pose explicitly |
| Lens distortion | One-time chessboard calibration, undistort every photo | Straightens lines so a single homography is valid |
| Segmentation | **Background-colour distance + Otsu** (MVP); GrabCut optional | See 1.3 |
| Dimensions | Length = max Feret diameter; width = extent ⟂ length; area | Rotation-independent, well defined, measurable with calipers |
| Interface | Command line + annotated PNGs | Fits 4 weeks; every stage saves an image you can inspect |

### 1.3 Segmentation: Otsu vs GrabCut vs alternatives

| Method | Pros | Cons | Verdict |
|---|---|---|---|
| Plain grayscale Otsu | Simplest | Fails if produce and surface have similar brightness; shadows join the object | no |
| **Background-colour distance + Otsu** | Uses colour; learns background automatically; brightness down-weighted (less shadow); few parameters | Needs a fairly uniform, contrasting surface; single object only | **MVP** |
| GrabCut | Better on soft/uneven edges | Slow, needs good initialisation, non-deterministic feel; in this code it runs at ≤1000 px so it is *coarser* on clean scenes | **[OPT]** `--method grabcut` |
| HSV/colour-range threshold | Good for one known fruit | Re-tune per fruit and lighting | no |
| Deep learning (U-Net, SAM) | Handles clutter | Needs data/labels/GPU; breaks the 4-week scope | not used. Only justified if you must handle cluttered backgrounds — then use a pretrained segmenter, not training from scratch |

### 1.4 Setup assumptions **[ASSUMPTION]**

- Camera on a tripod/stand (or phone on a stack of books), pointing **as close to straight down as practical**; fixed focus/zoom; same resolution and orientation as calibration; no digital zoom.
- Flat, matte, plain surface (white or black card, not glossy). Produce colour must differ from it (dates → white; tomatoes → white or black).
- Reference lies **flat on the same surface**, fully visible, not touching the produce, ideally at similar distance from the image centre as the produce.
- **One** piece of produce, well inside the frame (not near the border).
- Soft, even light (daylight near a window, two lamps at 45°, or a white sheet as diffuser). No flash, no hard shadows, no glare.
- Reference and produce together should fill a good part of the frame: object ≳ 1 % of image area, reference side ≳ 100 px.

### 1.5 MVP vs optional

| MVP (must ship) | Optional | Stretch |
|---|---|---|
| Calibration + saved JSON | GrabCut mode | Colour ripeness grading (§11) |
| ArUco or 4-click card reference | Height correction (`--camera-height-mm`, `--object-height-mm`) | Batch contact sheet, GUI |
| Otsu-based segmentation | Segmentation IoU vs hand masks | Multiple objects per photo |
| Length/width/area + sensitivity + warnings | | |
| Annotated outputs, CSV, evaluate.py, tests | | |

---

## 2. Project structure and dependencies

```
produce_sizer/
├── PLAN.md                   this document
├── requirements.txt
├── conftest.py               (empty; lets pytest find the package)
├── calibrate.py              one-time calibration CLI
├── generate_marker.py        makes the printable ArUco marker
├── measure.py                main CLI: photo(s) → measurements
├── evaluate.py               measured vs ground truth → metrics + plots
├── make_demo_scene.py        synthetic photo + calibration to test the install
├── sizer/
│   ├── config.py             all thresholds (heuristics!)
│   ├── errors.py             custom errors with hints
│   ├── calibration.py        calibrate, save, load, validate
│   ├── reference.py          ArUco detection / manual corners → homography
│   ├── segmentation.py       Otsu(+GrabCut) segmentation
│   ├── measure.py            outline→mm, Feret length/width, sensitivity
│   ├── visualize.py          annotated image
│   ├── pipeline.py           one-photo workflow + quality checks
│   ├── io_utils.py           CSV helper
│   └── synthetic.py          known-size synthetic scene (tests/demo)
├── tests/test_pipeline.py
├── calibration/              camera_calibration.json is written here
├── data/
│   ├── calibration_images/   put chessboard photos here
│   ├── photos/               produce photos
│   ├── masks/                optional hand-drawn masks
│   └── ground_truth_template.csv   copy to data/ground_truth.csv
└── outputs/                  per-photo folders, results.csv, evaluation/
```

| Package | Purpose | Version |
|---|---|---|
| Python | runtime | 3.10 – 3.12 (64-bit) |
| `opencv-python` | calibration, ArUco, segmentation, GUI clicks | `>=4.8,<5` (ArUco detector API needs ≥ 4.7) |
| `numpy` | arrays | `>=1.24,<3` |
| `matplotlib` | evaluation plots | `>=3.7,<4` |
| `pytest` | tests | `>=7.4,<9` |

Install only `opencv-python` (not `-headless` or `opencv-contrib-python` as well); the plain build provides the click window.

**Windows environment** (PowerShell, inside the project folder):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1          # prompt now starts with (.venv)
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use `cmd.exe` and `.venv\Scripts\activate.bat`.

---

## 3. Calibration and image acquisition

### 3.1 Why calibrate
Lenses bend straight lines (distortion) and the pixel scale depends on focal length. Calibration estimates the **camera matrix K** and **distortion coefficients**, once per camera+lens+resolution+zoom setting.

### 3.2 Target **[MVP]**
1. Use a chessboard with e.g. **10×7 squares → 9×6 inner corners** (an "inner corner" is where four squares meet).
2. Print on A4 at 100 % scale, glue onto something **rigid and flat** (cardboard, clipboard). A bent board ruins calibration.
3. **[MEASURE]** the printed square side with a ruler/caliper (e.g. over 5 squares ÷ 5). That value is `--square-mm`. (Calibration for *sizing* only needs the distortion and K; the metric scale at measurement time comes from the reference, but the correct square size keeps K physically consistent.)

### 3.3 Capture procedure
- Same camera, **same resolution, orientation, focus mode and zoom** you will use for produce. Lock focus if possible (phone: long-press AE/AF lock). Same distance range you will shoot at.
- Take **20–25 sharp photos** (≥ 10 are required by the code, 15+ recommended) → save into `data/calibration_images/`.
- Variety: board near/far; tilted ±30° left/right/up/down; board in all four corners and edges of the frame; some rotated 90°; board fills ~30–70 % of the frame. Don't only shoot it dead-centre and square-on.
- No motion blur, no glare on the board, whole board visible each time.

### 3.4 Run
```powershell
python calibrate.py --images data/calibration_images --cols 9 --rows 6 --square-mm 25.0
```
Saves `calibration/camera_calibration.json` (K, distortion, image size, RMS, per-image errors, board info) and debug images in `outputs/calibration_debug/` (detected corners + `undistort_preview.jpg`).

### 3.5 Verify, and recognise bad calibration
- **RMS reprojection error** (px): average distance between detected corners and where the model re-projects them. Rule of thumb: roughly ≤ 0.5–1.0 px is good; clearly higher means a problem. (Rule of thumb, not a guarantee.)
- Check the **per-image list**: one image far above the others → delete it, re-run.
- Check the **3×3 coverage grid** printed: all `True` is the goal.
- Open `undistort_preview.jpg`: straight edges (doorframes, board edges near the image border) should look straight on the right half.
- Red flags: RMS above ~1 px; principal point far from image centre; absurd focal length (compare with the phone/camera spec); distortion coefficients huge (|k1| ≫ 1); very few images. Fixes: more varied images, flatter board, sharper photos, `--fix-k3`.
- `load_calibration()` rejects missing/malformed files; `measure.py` rejects photos whose size ≠ calibration size.
- Recalibrate if you change lens, zoom, resolution, or switch phone/camera app mode (stabilisation/crop modes change geometry).

### 3.6 Reference marker **[MVP]**
```powershell
python generate_marker.py --marker-mm 60
```
Print `marker_id0.png` at the width the script tells you (100 % scale, no "fit to page"), stick it flat on card. **[MEASURE] the printed black square with a ruler** — that measured number is `--marker-mm`. Printer scaling errors directly become sizing errors.
*Alternative:* a credit card (ISO 85.60 × 53.98 mm) with `--ref card` — less precise because you click corners, and the card edges are rounded.

### 3.7 Photo capture guidelines for each produce photo
1. Place surface; put marker/card flat, one side of the produce, **gap ≥ 1 produce width**, not covered.
2. Place the produce on the surface (lying flat on its largest side for a date; tomato stem up).
3. Camera above, lens parallel to table as best you can (a phone bubble-level app helps). Centre the scene.
4. Tap to focus on the table/produce, use a 2-s timer, take 2–3 shots and keep the sharpest.
5. **[MEASURE]** record camera height Z (lens to table) and produce height h (thickness) in a notebook — needed for the optional correction and for the error discussion.

---

## 4. Algorithms and equations

### 4.1 Camera model and distortion
A 3-D point (X,Y,Z) in camera coordinates projects to normalised coordinates x = X/Z, y = Y/Z. Radial and tangential distortion (OpenCV model, 5 coefficients k₁,k₂,p₁,p₂,k₃), with r² = x² + y²:

x_d = x(1 + k₁r² + k₂r⁴ + k₃r⁶) + 2p₁xy + p₂(r² + 2x²)
y_d = y(1 + k₁r² + k₂r⁴ + k₃r⁶) + p₁(r² + 2y²) + 2p₂xy

Pixels: u = f_x·x_d + c_x, v = f_y·y_d + c_y, i.e. K = [[f_x,0,c_x],[0,f_y,c_y],[0,0,1]] (units: pixels).
`cv2.calibrateCamera` minimises the reprojection error over all chessboard views. `cv2.undistort` inverts the distortion (with `alpha=0`, so no black borders).

### 4.2 Pixel → millimetre (plane homography)
Points on the table plane (Z_world = 0) with plane coordinates (X, Y) in mm map to pixels by

s·[u, v, 1]ᵀ = H_p·[X, Y, 1]ᵀ,  H_p is 3×3 (up to scale s).

Four known correspondences (marker corners in mm ↔ detected pixels) determine H_p exactly (`cv2.getPerspectiveTransform`). We use its inverse H = H_p⁻¹ (pixels → mm). For marker side a: corners (0,0), (a,0), (a,a), (0,a). Because H models perspective, camera tilt relative to the table is automatically corrected **for points on the table plane**.
Local scale at a pixel p (mm/px) = √(‖H(p+e_x)−H(p)‖ · ‖H(p+e_y)−H(p)‖). In a perfect top-down view it is constant; its variation is a perspective indicator (the code warns at > 5 % difference between object and reference).

### 4.3 Segmentation (MVP)
1. Gaussian blur (σ ≈ 0.2 % of image size) → convert to CIELAB (L*, a*, b*; perceptual colour space).
2. Background colour **b̄** = per-channel median of a border ring (excluding the reference area).
3. Distance d(x) = √( (w_L·ΔL*)² + Δa*² + Δb*² ), w_L = 0.5 (< 1 so shadows, which mainly change brightness, count less). Pixels inside the reference area set to 0.
4. **Otsu's method** picks the threshold T maximising between-class variance σ²_B(T) = ω₀(T)ω₁(T)(μ₀(T) − μ₁(T))² on the histogram of d. Lower-bounded by `min_threshold_de`.
5. Morphological opening/closing, fill holes, keep exactly one connected component; reject if a second large component exists (multiple/overlapping objects), if the mask touches the border, or covers > 50 % of the image.

### 4.4 Reference detection
ArUco: `ArucoDetector.detectMarkers` returns sub-pixel corners in the marker's own order TL,TR,BR,BL → used directly. Card mode: you click TL,TR,BR,BL; wrong order/mirroring is detected via the sign of the polygon's signed area.

### 4.5 Dimensions
Outline points → mm with H. Convex hull Hₘ in mm.
- **Length** L = max over hull point pairs of ‖pᵢ − pⱼ‖ (maximum Feret/caliper diameter); unit vector **û** along that pair.
- **Width** W = max(p·v̂) − min(p·v̂) with v̂ ⟂ û.
- **Area** A = polygon area of the outline (shoelace), mm².
(Contour pixels are pixel *centres*, so lengths can be biased by up to ≈ 1 px total; `evaluate.py` will show any systematic bias.)

### 4.6 Error sources and the object-height effect
- **Height (largest systematic effect for tall produce).** H is correct only for the table plane. For a camera at height Z above the table looking straight down, a feature at height h has apparent size ≈ true·Z/(Z−h), so a table-plane scale **overestimates**. For a silhouette near mid-height, first-order correction: true ≈ measured · (Z − h/2)/Z (areas × that factor squared). The code applies this only if you pass both `--camera-height-mm` and `--object-height-mm`, and otherwise warns. This is an approximation; whether it improves your data must be checked in validation.
- **Camera tilt:** corrected for the plane by H, but a tilted camera also sees the *sides* of a tall object, enlarging/shifting the silhouette. Prefer top-down.
- **Perspective extrapolation:** a *small* reference far from the object makes H sensitive to corner noise. The "sensitivity" the program prints re-computes the result with reference corners randomly perturbed by an **assumed** σ = 0.5 px (config). It is a *sensitivity indicator*, not a full uncertainty budget (it ignores segmentation, height, printing and ruler errors). In the synthetic demo (a 50 mm marker far from a 120 mm object in a tilted view) it came out relatively large, which illustrates the point: bigger reference, closer to the object, shot closer to top-down.
- **Shadows/reflections** shift the mask edge; **blur** softens boundaries; **ambiguous boundaries** (stem, calyx, wrinkles) change what "length" means; **pixel size** (mm/px) sets the resolution floor (printed as "1 px = … mm").

### 4.7 Why not other approaches?
Stereo/structure-from-motion or depth cameras measure height too but need hardware or many photos; a calibrated single-view planar method is the simplest defensible approach for the course scope.

---

## 5. Code
All code is in the project folder; **every file runs as listed in the structure above.** Quick map:

| File | Purpose |
|---|---|
| `calibrate.py` | detect chessboard corners (sub-pixel), `calibrateCamera`, per-image errors, coverage check, undistort preview, save JSON |
| `generate_marker.py` | printable ArUco marker + print-size instructions |
| `measure.py` | CLI: loads calibration, runs the pipeline on one or many photos, prints results, appends `outputs/results.csv` |
| `sizer/pipeline.py` | load/validate → blur/light checks → undistort → reference → segment → measure → save images/JSON |
| `sizer/reference.py` | ArUco detection, click UI (`Enter` accept, `r` reset, `Esc` cancel), homography, order/size checks |
| `sizer/segmentation.py` | method of §4.3 (+ GrabCut) with failure checks |
| `sizer/measure.py` | §4.5 and sensitivity, height correction |
| `evaluate.py` | §6 metrics/plots; optional IoU/Dice |
| `tests/test_pipeline.py` | 11 automated tests (synthetic scenes with known size; failure cases) |

**How manual reference selection works:** `python measure.py photo.jpg --ref card --card-mm 85.6 53.98` opens the *undistorted* photo; click the card's four corners **top-left, top-right, bottom-right, bottom-left as seen on the card (use the card's long side as "width")**; press **Enter**. Your clicks are saved to `outputs/<photo>/ref_corners.txt`; to reproduce without clicking, pass `--ref-corners "x1,y1,...,x4,y4"` (undistorted-image pixel coordinates).
**Correcting a bad mask:** MVP has no mask editor. Fix the cause (lighting, surface, separation) and retake. (**[OPT]** idea: add click-to-paint/erase with `cv2.setMouseCallback`.)

**Failure handling** (each raises a clear message + hint and still writes debug images and `failure.txt` into `outputs/<photo>/`):

| Situation | Behaviour |
|---|---|
| Missing/unreadable file | `ImageInputError` |
| Calibration missing, malformed, wrong size vs photo | `CalibrationError` (RMS/principal-point issues = warning) |
| Blurry / too dark | `BlurError` / `LightingError` (warnings with `--ignore-quality`); saturation → warning |
| Marker not found / wrong id / too small / bad click order | `MissingReferenceError` |
| No object, low contrast | `SegmentationError` |
| Touching/overlapping or several objects | `MultipleObjectsError` |
| Object cut by image border | `IncompleteSegmentationError` |
| Strange mask shape | warning (solidity), strong perspective → warning |

The blur threshold (`blur_var_min`) is a heuristic: the program prints the sharpness value per photo; take some photos you consider sharp, look at the values, and set the threshold below them.

---

## 6. Validation and evaluation

### 6.1 Ground truth **[MEASURE]**
- Choose and write down definitions: *length* = longest distance between two points on the outline; *width* = largest distance perpendicular to it. Mark the produce's axes lightly or measure with a **digital caliper** (a ruler is coarser; record its resolution, e.g. 1 mm).
- Measure each item **3 times**, record the mean; the spread of the 3 readings estimates ground-truth noise.
- Photograph the item exactly as measured (same orientation, lying flat). Name the photo e.g. `date01.jpg` and add a row to `data/ground_truth.csv` (copy the template): `image,gt_length_mm,gt_width_mm,notes`.
- Sample plan **[CHOICE]**: e.g. ≥ 20–30 items per fruit type, covering the size range; also a few repeated photos of one item (repeatability) and a few shots at different positions in the frame.

### 6.2 Metrics (error e = measured − ruler, n items, units mm)
- Bias = (1/n) Σ eᵢ  (systematic over/under-estimate)
- MAE = (1/n) Σ |eᵢ|
- RMSE = √((1/n) Σ eᵢ²)
- SD of error = √(Σ(eᵢ − ē)²/(n−1)) (random scatter); 95 % limits of agreement ≈ bias ± 1.96·SD
- MAPE = (100/n) Σ |eᵢ|/gtᵢ  (%)
- Slope of measured-vs-ruler fit (≈ 1 if no scale error)
- Segmentation (optional): IoU = |P∩G|/|P∪G|, Dice = 2|P∩G|/(|P|+|G|) between your mask P and a **hand-drawn mask G** (draw on `outputs/<name>/undistorted.png`, save as `data/masks/<name>.png`).

```powershell
python evaluate.py --results outputs/results.csv --truth data/ground_truth.csv --masks-dir data/masks
```
Outputs `outputs/evaluation/summary.csv`, `per_item_errors.csv`, `error_plots.png` (measured-vs-ruler scatter with y=x line, Bland–Altman plot).

### 6.3 Reporting without inventing results
Report only what `summary.csv` says, with n, camera, distance, lighting, surface, and the thresholds used. Say "on my n=… photos, bias was … mm", never "the system is X % accurate" in general. Evaluate **segmentation separately** (IoU/Dice) from **measurement** (mm error) to see whether errors come from the mask or from calibration/scale. Suggested table: per-fruit rows × (n, bias, MAE, RMSE, SD, MAPE) for length and width; suggested plots: scatter, Bland–Altman, error vs. position in frame, error vs. produce height.
**Diagnosing sources of error:** look at the worst 3 items' `annotated.png`; compare error vs. (a) object height, (b) distance from the reference, (c) distance from image centre, (d) reference size in pixels, (e) warnings issued; run a ruler-in-photo sanity check (measure a known flat object like a coin → near-zero height error isolates calibration/scale).

---

## 7. Visualization and interface
**Inputs:** photo path(s), reference mode (`aruco` + measured `--marker-mm`, or `card`), calibration file; optional `--method grabcut`, heights, `--show`.
**Outputs** in `outputs/<photo>/`: `undistorted.png`, `reference.png` (green polygon = reference), `distance.png` (colour-distance map), `mask.png`, **`annotated.png`** (mask overlay, red length axis, yellow width axis, labelled mm, warnings), `result.json`, `failure.txt` (on failure); plus `outputs/results.csv` (one row per run).
**Inspecting failures:** open `reference.png` first (is the reference right?), then `distance.png` and `mask.png` (is the object separated?), then `annotated.png`.

---

## 8. Windows step-by-step

1. **Install Python 3.11** from python.org; tick *Add python.exe to PATH*. Check: `py --version`.
2. Unzip the project, e.g. to `C:\Users\<you>\produce_sizer`; open PowerShell there: `cd C:\Users\<you>\produce_sizer`.
3. Create/activate the environment and install packages (see §2).
4. **Smoke test with synthetic data (no camera needed):**
   ```powershell
   python -m pytest -q
   python make_demo_scene.py
   python measure.py data/photos/synthetic_demo.png --calib calibration/demo_calibration.json --ref aruco --marker-mm 50
   ```
   Open `outputs\synthetic_demo\annotated.png`. (The true object is 120×80 mm; this only checks the code, not real accuracy.)
5. Print the chessboard (any "OpenCV chessboard 10x7 pattern" PDF) and the marker (`python generate_marker.py --marker-mm 60`). Measure the printed sizes.
6. Take 20–25 calibration photos → `data\calibration_images\`. Run `python calibrate.py --images data/calibration_images --cols 9 --rows 6 --square-mm <measured>`.
7. Take produce photos with the same camera settings → `data\photos\`, e.g. `date01.jpg`.
8. `python measure.py data/photos/date01.jpg --ref aruco --marker-mm <measured>` (many: `data/photos/*.jpg`).
9. Fill `data\ground_truth.csv`, then `python evaluate.py`.

**Troubleshooting**

| Symptom | Likely cause / fix |
|---|---|
| `py` not recognised | reinstall Python with PATH option |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `module 'cv2' has no attribute 'aruco'` / `ArucoDetector` | `pip uninstall opencv-python opencv-contrib-python opencv-python-headless -y`, then `pip install "opencv-python>=4.8,<5"` |
| `ModuleNotFoundError: sizer` | run commands from the project root folder |
| "Photo size differs from calibration size" | different resolution/orientation/zoom than calibration; recalibrate or reshoot |
| Calibration: "Only N usable images" | board partly cut off, blur, wrong `--cols/--rows` (they are *inner* corners) |
| No marker found | glare, marker too small/blurred, white border cropped, printed mirrored |
| `BlurError` | steady camera/timer; or tune `blur_var_min` after inspecting printed values |
| "touches the image border" | move produce inward / zoom out |
| Mask includes shadow | softer light, lighter surface, raise contrast; try `--method grabcut` |
| Click window doesn't open | use `--ref-corners` |

---

## 9. Limitations and responsible claims
- Measures the **silhouette seen from above on the table plane**; not volume, not hidden dimensions.
- Tall/round items (tomatoes) suffer height-induced overestimation unless corrected; the correction is first-order and unvalidated until you test it.
- Non-flat table, bent reference, curled card, or printer scaling errors transfer directly to the result.
- Camera movement/focus shift between calibration and use invalidates K; unstable zoom/stabilisation modes can too.
- Occlusion, touching fruit, strong shadows, glare, and low contrast break segmentation (several are detected; subtle cases may not be).
- Ambiguous boundaries (stems, calyx, skin wrinkles) make "ground truth" itself fuzzy.
- ArUco corner detection can fail at steep angles or low resolution.
- The program's "sensitivity" and "reliability" flags are **diagnostics, not confidence intervals**. The 0.5 px reference noise is an **assumption**. Every threshold is a heuristic.
- **What you may claim:** only the measured error statistics from your own validation set, with its conditions. **Not** claim: general accuracy, performance on other fruit/cameras/lighting, or targets (e.g. "±2 mm") as achievements — a target is a target until your data show it.

---

## 10. Four-week schedule (≈ 10–12 h/week; adjust)

| Week | Goals & tasks | Deliverables | Done when |
|---|---|---|---|
| **1 — Setup + calibration** | Install env, run tests/demo; print chessboard + marker; take 20–25 calibration photos; run `calibrate.py`; read the code once | `camera_calibration.json`, calibration debug images, notes on measured square/marker sizes, a first real photo measured | RMS and coverage checked, undistort preview looks straight, demo passes, one real photo gives a plausible result and annotated image |
| **2 — Capture + core pipeline on real data** | Build produce photo set (≥ 30 photos, 2 fruit types, varying positions); tune `config.py` using a *tuning subset*; fix lighting/surface; ensure failures give clear messages | `data/photos`, tuned thresholds recorded, `results.csv` | ≥ 90 % of the photos you consider "good" run without error (target is yours to choose), failures understood |
| **3 — Validation** | Caliper ground truth (3 readings each); fill `ground_truth.csv`; run `evaluate.py`; hand masks for ~10 items (IoU); investigate worst cases; try height correction on tomatoes and compare | `summary.csv`, plots, error-analysis notes | Tables/plots generated from **held-out** photos (not the ones used for tuning); bias/MAE/RMSE per fruit reported honestly |
| **4 — Polish + report** | Fix top 2–3 issues; add tests for any bugs found; write report/README, limitations, demo screenshots; (stretch only if all done) | Final code, report, 3–5 annotated examples, 2-min demo video/slide | Fresh-clone run following §8 works; report states only measured results |

**Trade-offs that protect the MVP:** drop GrabCut, height correction, IoU, and the stretch goal first; keep ArUco only (skip card clicking) if time is short; use one fruit type if the second causes trouble; freeze the thresholds at end of week 2; never tune on validation photos.
**Stretch phase (only after week-3 deliverables are done):** §11.

---

## 11. [STRETCH] Colour-based ripeness / quality grading
Do **not** start until sizing is validated. Keep in a separate module (e.g. `sizer/ripeness.py`) so sizing never depends on it.
- **Data:** ≥ 30–50 items per grade per fruit, photographed over several days/batches; grade labels from a defined rubric (e.g. dates: khalal/rutab/tamr; tomatoes: green → breaker → red), ideally by someone other than you or by two raters (check agreement).
- **Lighting control:** fixed diffuse light, fixed white balance/exposure (manual mode), a grey/white reference patch (e.g. a printed white-balance card) in every photo; avoid mixed light sources.
- **Features (classical):** mean/median/percentiles of masked-pixel hue/saturation or CIELAB a*, b*; a few texture/gloss statistics. Classifier: thresholds on a* or a small model such as logistic regression / k-NN — no deep learning.
- **Validation:** train/test split by *item and batch* (not by photo), confusion matrix, per-class precision/recall; report n. Colour is an indirect proxy for ripeness; don't claim it measures sugar content or taste.
- **Effort:** roughly 1–2 extra weeks (data + labelling dominate). Skipping it should not affect your grade/portfolio story for the sizing system.

---
## Addendum: calibration with mixed-orientation / few photos
- `calibrate.py --normalize-orientation` rotates portrait photos to landscape so they count as one camera setup; the choice is stored in the calibration JSON and applied automatically to produce photos by `measure.py`.
- The robust `findChessboardCornersSB` detector is used when the classic detector fails.
- `--fix-k3` stabilises the distortion model when you have fewer than ~15 images; `--min-images N` lowers the minimum (use with care).
- Example for the 13 WhatsApp photos supplied: `python calibrate.py --images data/calibration_images --cols 9 --rows 6 --square-mm <measured> --normalize-orientation --fix-k3` (11 detected; RMS ≈ 1.15 px, slightly above the 1 px rule of thumb).

## Addendum: multi-object photos with a ruler (`measure_multi.py`)
- Use when a photo has several pieces of produce and only a ruler for scale. Pick two graduation marks far apart (e.g. 0 cm and 20 cm) in Paint, note their pixel (x, y) in the ORIGINAL photo, then:
  `python measure_multi.py data/photos/straw5.jpeg --scale-points 762,1148,786,220 --scale-mm 200`
- Calibration is automatically rescaled when the photo is a resized (not cropped) copy of the calibration size (e.g. WhatsApp 960x1280 vs 1200x1600).
- Limits: one scale for the whole image (camera tilt NOT corrected), height not corrected unless you pass `--camera-height-mm` and `--object-height-mm`, pale/low-contrast edges can give incomplete masks, touching pieces merge, pieces cut by the border are reported but not measured. Outputs: `outputs/<photo>_multi/annotated.png`, `result.json`, and `outputs/results_multi.csv`.
- Photo-to-photo agreement is only a repeatability check; accuracy still requires caliper ground truth and `evaluate.py`-style comparison.

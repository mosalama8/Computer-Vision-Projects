# ParkSense — Smart Parking Occupancy Counter

ParkSense is a local, explainable parking-bay occupancy counter built with
**Python, OpenCV and FastAPI**. Point it at a camera video or still image, draw
polygon regions of interest (ROIs) over each parking bay, optionally provide an
empty-lot baseline, and watch a browser dashboard classify every bay as
`occupied`, `free` or `uncertain` with confidence and evidence scores. Every
state change is logged locally in SQLite, charted over the day and exportable
as CSV. Image processing and storage run locally. The optional Dataset tab
connects to Hugging Face to browse PKLot and retrieves only the image you select;
there is no telemetry or frontend build step.

> [!IMPORTANT]
> No parking-lot images or evaluation results are bundled with this repository.
> The dashboard browses real PKLot images hosted on Hugging Face. Gallery
> previews are loaded remotely; only the selected image is cached locally.
> No real-world accuracy claim is made until results have been evaluated
> against manually checked labels.

---

## Contents

- [What it does](#what-it-does)
- [Screens at a glance](#screens-at-a-glance)
- [Architecture](#architecture)
- [Scope: core vs stretch](#scope-core-vs-stretch)
- [Prerequisites and setup](#prerequisites-and-setup)
- [Run the app](#run-the-app)
- [Using the dashboard](#using-the-dashboard)
- [Calibration and ROI definition](#calibration-and-roi-definition)
- [Still-image vs video mode](#still-image-vs-video-mode)
- [Detection logic](#detection-logic)
- [Logging, trends and CSV exports](#logging-trends-and-csv-exports)
- [Labels and evaluation](#labels-and-evaluation)
- [Adding cameras](#adding-cameras)
- [Limitations and failure cases](#limitations-and-failure-cases)
- [Troubleshooting](#troubleshooting)
- [Testing and linting](#testing-and-linting)
- [Project layout](#project-layout)
- [Documentation](#documentation)
- [Future work](#future-work)
- [License](#license)

---

## What it does

- **Live annotated view** — bay polygons outlined and colour-coded
  (`occupied` = red, `free` = green, `uncertain` = amber) with bay labels,
  occupancy count/percentage, confidence/evidence indicators, processing
  stats and warnings. Snapshot export saves the annotated JPEG.
- **Configurable cameras and ROIs** — cameras live in a readable YAML file.
  Draw, move, insert/delete vertices, generate grids, undo and save polygon
  ROIs directly in the dashboard, or edit YAML by hand. Named ROI presets can
  be saved, applied and deleted.
- **Explainable per-bay detection** — combines Canny edge density, optional
  empty-lot baseline difference (with illumination normalisation) and an
  OpenCV MOG2 foreground boost. Each bay reports its own score, confidence
  and evidence values; genuinely ambiguous bays are `uncertain` rather than
  forced into a guess.
- **Video and still-image modes** — video gets playback controls (pause,
  step, seek, resume, restart), temporal EMA + hysteresis smoothing and
  MOG2; stills are single-frame estimates and are explicitly marked as having
  no temporal smoothing.
- **Stability checks** — camera shake/shift, sudden scene change and blur
  force bays to `uncertain` until frames are stable.
- **Local history and exports** — SQLite occupancy samples and bay events,
  a day occupancy trend chart, event log, snapshot export and CSV downloads.
- **Honest evaluation tooling** — an outline-only label-template helper, an
  offline evaluator reporting decisive accuracy, strict accuracy, coverage,
  per-class precision/recall/F1, confusion matrix and per-bay metrics, and
  evaluation reports.
- **Failure handling** — missing/empty/undecodable media, bad or mismatched
  baselines, out-of-frame or tiny polygons, overlapping ROIs and invalid
  config produce readable messages, warnings or HTTP errors instead of
  crashing.

## Screens at a glance

The dashboard is a single page with five tabs:

| Tab | What is there |
|---|---|
| **Live** | Annotated frame with polygon overlays, occupancy summary, bay cards with evidence bars, alerts, playback transport, snapshot button, event log, source/camera controls and source information. |
| **Calibrate** | ROI editor canvas (select, move, draw, insert/delete vertex, grid helper, undo, reset, per-bay list), empty-lot baseline capture/upload/preview/delete, detection/smoothing/stability/logging settings, camera source settings, ROI presets. |
| **Dataset** | Browse real PKLot parking-lot images hosted by Hugging Face; retrieve one selected image at a time. |
| **Trends** | Occupancy trend chart (24 h default, selectable range), summary stats, transition/event table, CSV export links. |
| **Help** | Quick start, how evidence is computed and calibration tips. |

### Application screenshots

The screenshots below show the current dashboard using a real image selected
from the remotely hosted PKLot dataset. They demonstrate the interface and
workflow; they are not evaluation results or evidence of measured accuracy.

**Live dashboard — annotated parking-space occupancy view**

![ParkSense live dashboard](docs/images/live-dashboard.webp)

**Public dataset browser — remotely hosted PKLot image gallery**

![ParkSense public dataset browser](docs/images/public-dataset-gallery.webp)

## Architecture

```
Browser (vanilla HTML/CSS/JS — no build step, no CDN)
   │ polls /api/state, fetches /api/frame, calls /api/* actions
   ▼
FastAPI app (parksense/api.py)
   │ ConfigStore (YAML + .bak)   Storage (SQLite)   RuntimeManager
   ▼
CameraRuntime worker thread (parksense/runtime.py)
   │ FrameSource (VideoSource | ImageSource)
   │ StabilityMonitor ─► OccupancyEngine ─► draw_annotation
   ▼
state snapshot + annotated JPEG + raw frame + SQLite samples/events
```

Only the **active camera** runs at a time; switching cameras reloads the
worker with that camera's source, ROIs, baseline and settings. A single active
worker keeps the API and UI simple and avoids CPU oversubscription. Full module
tables, request flow, state fields, API routes and persistence locations are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Scope: core vs stretch

Built for a small team (about two people over roughly five weeks) with a
realistic Python/OpenCV stack:

| Area | Status |
|---|---|
| YAML cameras, editable polygon ROIs, ROI editor and presets | Core — implemented |
| `occupied` / `free` / `uncertain` classification with confidence and evidence | Core — implemented |
| Empty-lot baseline (capture or upload) with resolution checks | Core — implemented |
| Still-image single-frame mode with explicit no-smoothing caveat | Core — implemented |
| Video playback (pause/step/seek/replay), EMA + hysteresis, MOG2 boost, stability/blur checks | Core — implemented |
| Dashboard (annotated frame, stats, alerts, snapshot, event log) | Core — implemented |
| Clear errors, warnings and failure-case documentation | Core — implemented |
| Unit and FastAPI integration tests | Core — implemented |
| Label helper, evaluation CLI and leakage protocol | Core — implemented |
| **Stretch:** local SQLite occupancy logging, day occupancy trend chart, CSV exports of samples and events | Stretch — implemented |
| **Stretch:** editable presets, baseline upload, multi-camera config (one active at a time) | Additional extras — implemented |
| Concurrent multi-camera processing, analytics dashboards, authentication, real-world validation study | Not implemented — see [Future work](#future-work) |

## Prerequisites and setup

- **Python 3.11 or newer** (tested on Python 3.14.0 on Windows).
- A C-level OpenCV wheel installed through `opencv-python-headless` (bundled
  with `pip`; no system OpenCV, GPU, Node.js or browser build tools needed).
- A modern browser. The dashboard has no external network dependencies.

### Install

From the repository root:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
# Only needed for tests and linting:
pip install -r requirements-dev.txt
```

**macOS / Linux / Git Bash**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt   # optional: tests and linting
```

`pip install -e .` is optional; it installs a `parksense` console command in
addition to `python -m parksense`.

### Check the installation

```bash
python -m parksense check            # validates config, media, ROIs, baselines
python -m parksense check --strict   # non-zero exit on warnings too
```

### Tested environment

| Component | Version |
|---|---|
| OS / Python | Windows (`win32`) / CPython 3.14.0 |
| FastAPI / Uvicorn | 0.168.3 / 0.58.0 |
| Pydantic / PyYAML | 2.14.4 / 6.0.5 |
| OpenCV (`opencv-python-headless`) / NumPy | 5.1.0 (`cv2` 5.1.0) / 2.5.5 |
| pytest / httpx / ruff | 8.4.2 / 0.29.0 / 0.17.8 |

The project metadata declares Python `>=3.11`; only the versions above were
exercised here.

## Run the app

```bash
python -m parksense serve
```

Then open <http://127.0.0.1:8000/>.

On first run, copy the empty configuration template:

```powershell
Copy-Item configs/cameras.example.yaml configs/cameras.yaml
```

Open the **Dataset** tab and choose an image from PKLot. ParkSense retrieves
only that selected image and stores it temporarily in `data/dataset_cache/`;
it does not download the complete dataset. Selecting a new image replaces the
previous cached image and clears the old ROI polygons and baseline.

Dataset source: [Voxel51/PKLot on Hugging Face](https://huggingface.co/datasets/Voxel51/PKLot).
The dataset card identifies the license as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Original dataset authors: Paulo R. L. de Almeida, Luiz S. Oliveira, Alceu S. Britto Jr.,
Eunelson J. Silva Jr. and Alessandro L. Koerich. Preserve this attribution when
redistributing dataset-derived material. The project's MIT license does not
replace or override the dataset's separate license.

`serve` options:

| Option | Default | Meaning |
|---|---|---|
| `--config PATH` | `configs/cameras.yaml` | Camera configuration YAML |
| `--data-dir DIR` | `data` | Folder for DB, logs, baselines and snapshots |
| `--camera ID` | config `default_camera` | Camera to activate |
| `--host HOST` | `127.0.0.1` | Bind address (localhost only by default) |
| `--port PORT` | `8000` | Port |
| `--log-level LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `--retention-days N` | `30` | Days of samples/events to keep (minimum 1) |

> ParkSense has **no authentication or TLS**. Keep it bound to localhost. If
> you must expose it on a network, put an authenticated reverse proxy in front.

## Using the dashboard

1. **Live** — the annotated video plays (paced by `source.max_fps`). The side
   panel shows occupied/free/uncertain totals, occupancy percentage as a share
   of enabled bays, per-bay cards with state, confidence, fused score and
   edge/foreground/reference evidence, plus alerts for missing baselines,
   instability, errors and configuration warnings.
2. **Transport** — pause/resume, single-step, ±1 s seek and restart for video
   sources. Useful keys while on Live: `Space` toggles pause, `.` steps,
   `Shift+←`/`Shift+→` seek one second. Still-image cameras have these controls
   disabled (the API returns HTTP 400).
3. **Snapshot** — saves the current annotated frame to `data/snapshots/` and
   offers a download.
4. **Event log** — recent state changes (time, bay, old → new state, score,
   confidence) from SQLite.
5. **Calibrate** — draw ROIs, capture/upload/delete the empty-lot baseline,
   adjust settings, update the active camera source/name and manage ROI
   presets. See [Calibration and ROI definition](#calibration-and-roi-definition).
6. **Trends** — occupancy-over-time chart, peak/latest stats, transition table
   and CSV download buttons. See [Logging, trends and CSV exports](#logging-trends-and-csv-exports).
7. **Help** — quick start and an explanation of evidence scores.

The header lets you switch the active camera and reload `cameras.yaml` from disk.

## Calibration and ROI definition

ROIs are **pixel-coordinate polygons** on the source frame, stored per bay in
`configs/cameras.yaml`:

```yaml
bays:
  - id: A1
    name: A1
    polygon: [[96, 78], [214, 78], [214, 212], [96, 212]]
    enabled: true
    notes: ""
```

- Coordinates use the source frame's pixel grid: origin at the top-left, `x`
  to the right, `y` down. At least 3 finite, non-negative `[x, y]` vertices
  are required.
- Bay `id`s are 1–24 characters from letters, digits, `-` and `_`, unique per
  camera. Disabled bays stay in YAML but are not evaluated.
- The polygon is rasterised and eroded (`mask_erode_px`, default 3 px) so
  painted lines, shadows and neighbouring vehicles at the border contribute
  less.
- Bays must lie inside the frame and be at least `min_bay_area_px` (default
  400 px²); tiny polygons are rejected on save and forced `uncertain` at
  runtime.
- Keep bays non-overlapping. Saving warns when two polygons overlap by more
  than 25% IoU.
- `configs/cameras.example.yaml` contains **no bay coordinates**; it is a
  template for adding your own views.

### Draw and save in the dashboard

1. Start the server and open **Calibrate**.
2. Pause on a clear, representative frame of the camera you want to calibrate.
3. Use **Draw bay** to click each corner, or the **Grid helper** (click the
   four outer corners of a rectangular block, choose rows/columns/gap, then
   generate bays). Drag vertices, double-click an edge to insert a vertex,
   drag inside to move a bay, and use `Delete`/`Backspace` to remove a selected
   vertex (at least 3 remain), `Enter`/click-first-point to close a polygon,
   `Esc` to cancel drawing. **Undo** drops unsaved edits.
4. Fit each polygon **inside** the painted bay lines and avoid aisle space.
5. Press **Save ROIs**. ParkSense validates geometry, rewrites
   `configs/cameras.yaml` (previous version kept as `cameras.yaml.bak`),
   recomputes derived data and restarts the camera runtime. Invalid input
   returns readable errors and leaves the old config on disk.

### Empty-lot baseline (strongly recommended)

A baseline is a photo of the **same camera view and resolution with the bays
empty** (no cars, people or movable objects). It gives each bay a reference for
edge density and enables pixel-difference evidence; it is the single largest
accuracy improvement and removes video warm-up.

- **Capture current frame** saves the current raw frame as
  `data/baselines/<camera>_<timestamp>_capture.jpg`. If predictions currently
  show occupied bays, ParkSense refuses (HTTP 409 in the API; a confirmation
  in the UI) because an occupied frame makes a poor baseline. `force=true`
  bypasses this.
- **Upload baseline** accepts a decodeable JPEG/PNG image (up to 20 MB, at
  least 64×48) that contains all current bay polygons.
- **Delete baseline** clears the reference and restarts without one.
- The **Live** badge shows *Baseline active* only when the baseline file is
  actually loaded and usable (`processing.baseline_used`). Missing files,
  decode failures and resolution mismatches are reported as warnings/alerts;
  a configure-but-missing baseline is never presented as active.
- If you move, bump, refocus or re-zoom the camera, or change its resolution,
  redraw ROIs and recapture the baseline.

### ROI presets

**Calibrate → Presets** saves the active camera's bay layout under
`configs/presets/<name>.json` (validated like Save ROIs), applies a preset to
the active camera, lists presets and deletes them. Presets never store
predictions or baselines.

Full field-by-field calibration guidance, recommended tuning order and a
calibration checklist are in [`docs/CALIBRATION.md`](docs/CALIBRATION.md).

## Still-image vs video mode

| Behaviour | Video (`source.type: video`) | Still image (`source.type: image`) |
|---|---|---|
| Input | Any video OpenCV can decode (e.g. MP4/H.264, MJPEG AVI) | JPEG/PNG/BMP image |
| Processing | Sequential frames paced by `source.max_fps`; optional `loop` | One static frame, processed once into the latest snapshot |
| Temporal smoothing | `TemporalSmoother` EMA + enter/exit hysteresis + uncertain persistence | **None** — every result is a single-frame estimate; clearly noted in the API/UI |
| MOG2 background model | Used as a **boost only**; warm-up frames when no baseline | Off |
| Playback controls | Pause, resume, step, seek, restart | Rejected with HTTP 400 |
| Stability monitor | Shift/frame-difference/blur checks | Blur check only (`static=True`) |
| Baseline | Optional, same resolution | Optional, same resolution |
| Best use | Live occupancy monitoring | Single-frame checks, tests, periodic snapshot workflows (replace the file and reload) |

In still mode the runtime exposes the same evidence and confidence fields, but
confidence is capped when relying only on edge evidence (see below). Because
there is no hysteresis, a still taken mid-arrival or with a crossing vehicle
inside a bay can differ from the settled result.

## Detection logic

For each enabled bay the `OccupancyEngine` builds the eroded polygon mask and
computes evidence in `[0, 1]`:

1. **Edge evidence** — Canny edge density inside the mask.
   - *With a baseline image*: z-scored against that bay's baseline edge mean
     and spread (`edge_baseline_sigma`, with noise floors
     `edge_baseline_floor`/`edge_scale_floor`) so textured asphalt and
     painted lines do not look like a car.
   - *Without a baseline*: scaled from raw edge density between `edge_low`
     (0.025) and `edge_high` (0.12).
2. **Reference evidence** — only with a baseline image. The frame is globally
   illumination-normalised against the baseline (mean/std fit) when
   `illumination_normalize: true`; the share of pixels differing by more than
   `reference_pixel_threshold` (18) is mapped from `reference_low` (0.03) to
   `reference_high` (0.16).
3. **Foreground evidence** — video only, OpenCV MOG2 foreground ratio inside
   the mask, mapped from `foreground_low` (0.06) to `foreground_high` (0.35).
   Shadows detected by MOG2 are ignored. It is a **boost only**:

   ```
   base  = Σ(weight_i × score_i) / Σ(weight_i)     # edge, plus reference if a baseline is loaded
   base  = 0.5 + (base - 0.5) × (1 - disagreement_penalty × (max(edge, ref) - min(edge, ref)))
   fused = base + (1 - base) × min(1, weight_foreground / static_weight_total) × fg_score
   ```

   Defaults: `weight_edge=0.45`, `weight_reference=0.25`,
   `weight_foreground=0.30`, `disagreement_penalty=0.35`. Without a baseline
   the static weight is edge only and reference is ignored.

**Why MOG2 is only a boost.** A background-subtraction model learns any
stationary object into its background. A car parked for a while would become
"background" and a naive MOG2-only detector would call the bay free. ParkSense
therefore relies on static edge + empty-lot reference evidence and uses MOG2
only to raise confidence when motion evidence exists. Low foreground alone can
never prove a bay is free.

**Thresholds and confidence** (defaults, editable):

| Fused score | State | Confidence |
|---|---|---|
| ≥ `occupied_threshold` (0.62) | `occupied` | `0.5 + 0.5 ×` margin past threshold (0.5 → 1.0), subject to caps |
| ≤ `free_threshold` (0.38) | `free` | same mapping below the free threshold |
| Between | `uncertain` | `0.15 + 0.34 × closeness` to the nearest threshold, always < 0.5 |

`free_threshold` must be lower than `occupied_threshold` with a gap of at least
0.04. Confidence is capped at **0.65** for edge-only evidence (no baseline) and
**0.80** when using edge + MOG2 without a baseline. Each bay payload includes
its raw state, reason, notes, evidence sources and scores.

**Video temporal smoothing** (`TemporalSmoother`):
- Score EMA with `alpha` (0.35).
- Enter hysteresis `enter_frames` (4) and exit hysteresis `exit_frames` (6)
  consecutive consistent results before a committed state changes.
- Persistent ambiguity becomes `uncertain` after `uncertain_after` (3) frames.
- Still images bypass smoothing entirely.

**Stability and warm-up:**
- `StabilityMonitor` compares consecutive frames using phase correlation
  (shift > `max_shift_px` = 1.5 px), mean frame difference (>
  `max_frame_diff` = 0.08) and Laplacian variance (< `blur_min_variance` = 18)
  after resizing to `analysis_width` (320). Sustained instability for
  `unstable_frames` (3) forces every bay to `uncertain` with low confidence
  and a stability reason while preserving raw classifications in the payload.
  A single unstable frame is not enough to trigger the sustained alert.
- When a video has **no baseline**, the first `warmup_frames` (8) frames force
  every bay to `uncertain` (confidence ≤ 0.2, reason mentions warming up) while
  MOG2 learns the scene. With a baseline, warm-up is not needed.
- Bays smaller than `min_bay_area_px` or with invalid geometry are forced
  `uncertain` with an explanatory reason.

All parameters are documented in [`docs/CALIBRATION.md`](docs/CALIBRATION.md);
failure modes are in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Logging, trends and CSV exports

- **Storage:** SQLite in WAL mode at `data/parksense.db` (override the folder
  with `--data-dir`). Tables:
  - `samples(id, camera_id, ts, occupied, free, uncertain, total, occupancy_pct)`
  - `events(id, camera_id, ts, bay_id, from_state, to_state, score, confidence)`
  Timestamps are UTC ISO-8601.
- **Sampling:** while a camera is actively running with `logging.enabled`
  (default true), one sample is stored every `logging.sample_interval_seconds`
  (default 10 s, range 1–3600). Events are stored on every bay state change
  (not on every frame).
- **Retention:** rows older than `--retention-days` (default 30, minimum 1) are
  pruned when the database opens. The database can be deleted while stopped
  and is recreated on next start. Snapshots in `data/snapshots/` are not
  auto-pruned.
- **Trends tab:** `GET /api/trends?camera_id=&hours=&bucket_minutes=` returns
  sample-weighted occupancy buckets for the active camera (24 h default,
  selectable range; bucket size chosen from the range or overridden). The UI
  draws an SVG trend chart with local-timezone labels. History is per camera.
- **CSV exports:** links on Trends and API routes
  `GET /api/export/samples.csv` and `GET /api/export/events.csv` serve
  attachments. `camera_id` omitted means the active camera; `camera_id=all`
  exports every camera. Columns:

  | File | Columns |
  |---|---|
  | `samples.csv` | `timestamp_utc, camera_id, occupied, free, uncertain, total, occupancy_pct` |
  | `events.csv` | `timestamp_utc, camera_id, bay_id, from_state, to_state, score, confidence` |

- **Other API data:** `GET /api/events?camera_id=&limit=` returns recent events
  newest first (limit 1–500). Full endpoint and state-shape documentation is
  in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Labels and evaluation

ParkSense includes tools for manually labelling parking bays and comparing
detector output against those labels. No measured real-world accuracy results
are included in this repository.

### Collect labels honestly

```bash
python -m parksense label-template --config configs/cameras.yaml \
  --camera pklot-public --count 1 --out data/validation/pklot-public
```

The label-template helper does not use detector predictions. It creates
outline-only guide images and a labels file whose bay states start as
`unlabeled`. Manually label each visible bay as `occupied` or `free`; leave
ambiguous bays unlabeled.

### Score manually checked labels

```bash
python -m parksense evaluate \
  --config configs/cameras.yaml --camera pklot-public \
  --labels data/validation/pklot-public/labels.json \
  --out reports/pklot-evaluation.json
```

The evaluator reports decisive accuracy, strict accuracy, coverage, per-class
precision/recall/F1, a confusion matrix and per-bay metrics. Keep tuning and
evaluation images separate. Do not report a metric unless its labels were
checked independently and the evaluation procedure is documented. See
[`docs/EVALUATION.md`](docs/EVALUATION.md) for the protocol.

ParkSense is a classical computer-vision prototype with explainable evidence,
not an enforcement-grade or safety-critical system. It outputs `uncertain`
when evidence is ambiguous and caps confidence without a baseline, but it
cannot know when a confident decision is wrong. Key failure cases (full table
in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)):

| Situation | Behaviour and mitigation |
|---|---|
| **Shadows** (clouds, buildings, trees) | Sharp shadow edges raise edge/reference difference; low-confidence or `uncertain` results. Prefer diffuse light or condition-specific baselines. |
| **Lighting extremes** (glare, sunset, night, wet lens) | Contrast can vanish or saturate; global normalisation only removes smooth brightness changes. Recalibrate for the condition or accept lower confidence. |
| **Camera movement / bump / shake** | Shift, frame difference or blur forces all bays `uncertain` while unstable; a permanent move is not auto-corrected — redraw ROIs and recapture the baseline. |
| **Out-of-focus / motion blur** | Laplacian variance below `blur_min_variance` forces `uncertain`. |
| **Occlusion** (vans, trucks, people, poles, foliage) | A large vehicle can spill into neighbouring bays; the detector has no object-level reasoning. Keep polygons tight and views clear. |
| **Crossing vehicles** | A car crossing the aisle briefly enters a polygon only if ROIs extend into it; video hysteresis rejects short crossings, stills have no smoothing. |
| **Arrivals/departures** | State flips only after `enter_frames`/`exit_frames` consistent frames plus EMA; partial cars can sit in `uncertain` during transitions. |
| **Overlapping / tiny / out-of-frame ROIs** | Rejected or warned on save; overlapping bays can count one car twice. |
| **MOG2 absorption** | A long-parked car is learned into the background, but MOG2 is only a boost; a loaded baseline keeps edge/reference evidence meaningful. Without a baseline, evidence may fade and confidence is capped. |
| **Missing / wrong-resolution baseline** | Runtime reports it, works without reference evidence and caps confidence; `check` and warnings flag missing files or size mismatch. |
| **Occupied "empty" frame captured** | Capture refuses by default when predictions show occupied bays (409); confirm only if you are sure. |
| **Unreadable / missing / empty media** | Worker status becomes `error` with `error`/`error_hint`, `/api/frame` returns 503, and `check` reports the source problem. |
| **Ambiguous classifications** | Scores between thresholds stay `uncertain` with confidence < 0.5; conflicting edge/reference evidence is pulled toward 0.5. Inspect evidence bars and recalibrate if systematic. |
| **High-resolution / long runs** | Processing cost scales with frame size and FPS; logs grow unless retention prunes them, snapshots are kept until deleted. |

Recalibrate after camera moves, resolution changes, repainting or permanent
scene changes, persistent `uncertain` states on clearly empty/occupied bays, or
a parked car flipping to `free`.

## Troubleshooting

Run `python -m parksense check` first, then check the alert list on the Live
tab or the warnings in Calibrate. Common issues:

| Symptom | Quick fix |
|---|---|
| `No module named parksense` / missing dependency | Activate `.venv` and install from `requirements.txt`; run commands from the repo root. |
| `Address already in use` | Use `--port 8010` or stop the process using the port. |
| `Source media does not exist` | Paths in YAML are relative to the config file's folder; fix `source.path`. |
| Could not open video / no decodable frames | Re-encode as H.264 MP4 or MJPEG AVI (for example with ffmpeg). |
| First frames all `uncertain` | Expected during no-baseline warm-up, EMA settle or after instability/camera switch. Wait, or add a baseline. |
| Parked cars become `free` over time | No/bad baseline; capture a genuine empty-lot baseline for the same view and resolution. |
| Baseline badge not "active" / warnings | Missing, unreadable or wrong-resolution baseline; upload/capture at the current resolution. |
| Capture baseline returns 409 | Current frame shows occupied bays; pause on an empty frame or explicitly confirm. |
| Still-image playback returns 400 | Expected: stills have no transport controls or smoothing. |
| Trends chart empty | Wait for a logged sample interval while running, or check `camera_id` and `logging.enabled`. |
| Need to reset history | Stop the server and delete `data/parksense.db*`; it is recreated on next start. |
| Evaluation errors about unknown labels/camera | Only `occupied`/`free` (plus skip values) are valid, and `camera_id` in labels must match `--camera`. |

More detailed diagnosis is in [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).

## Testing and linting

```bash
python -m pytest -q
python -m ruff check parksense tests
```

Run the test suite and lint checks in your own environment before publishing.
Test fixtures create temporary images and videos; they are not included as
real-world dataset samples and do not establish real-world accuracy.


## Project layout

```text
smart-parking-counter/
├── configs/
│   ├── cameras.example.yaml
│   └── presets/.gitkeep
├── data/
│   ├── baselines/
│   ├── dataset_cache/       # selected PKLot image only; gitignored
│   ├── logs/
│   ├── samples/
│   ├── snapshots/
│   └── validation/
├── docs/
├── parksense/
│   ├── api.py
│   ├── config.py
│   ├── detector.py
│   ├── evaluation.py
│   ├── runtime.py
│   ├── sources.py
│   └── web/
├── reports/
├── tests/
├── .gitignore
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

The local `configs/cameras.yaml`, selected dataset image, database, snapshots,
logs and evaluation outputs are not committed.

## License

MIT — see [`LICENSE`](LICENSE). The repository does not bundle dataset images. PKLot remains hosted by its
maintainers; gallery previews are streamed from Hugging Face and only the
selected image is cached locally for processing.

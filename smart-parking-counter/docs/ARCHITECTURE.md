# Architecture

ParkSense is a local, single-machine web application. A FastAPI process serves
both a dependency-free browser dashboard and a small JSON API, and runs one
active camera worker thread that reads a video or still image, classifies each
parking bay and publishes a snapshot. Everything (configuration, SQLite history,
logs, baselines, snapshots) lives in the project folder.

```
Browser (vanilla HTML/CSS/JS, no build step)
   │  polls /api/state, fetches /api/frame, calls /api/* actions
   ▼
FastAPI app (parksense/api.py)
   │  ConfigStore (YAML, backups)   Storage (SQLite)   RuntimeManager
   ▼
CameraRuntime worker thread (parksense/runtime.py)
   │  FrameSource (VideoSource | ImageSource)
   │  StabilityMonitor ──► OccupancyEngine ──► draw_annotation
   ▼
state snapshot + annotation.jpg + raw frame + samples/events/snapshots
```

## Modules

| Module | Responsibility |
|---|---|
| `parksense/cli.py` | Entry point: `serve`, `evaluate`, `label-template`, `check`. |
| `parksense/config.py` | Pydantic v2 models, validation, YAML load/save (`.bak` backup), path resolution relative to the YAML file, `config_warnings()`, `ConfigStore`. |
| `parksense/geometry.py` | Polygon area/bbox/IoU, point-in-polygon, rasterised (and optionally eroded) bay masks, bilinear `grid_polygons()` helper. |
| `parksense/io_utils.py` | Image read/write with actionable `MediaError`s, JPEG encoding, SHA-256 helpers. |
| `parksense/sources.py` | `VideoSource` (OpenCV capture: seek, restart, loop, FPS metadata) and `ImageSource` (static frame); factory `make_source()`. |
| `parksense/detector.py` | `OccupancyEngine` (evidence extraction, fusion, confidence, state machine, warm-up), `TemporalSmoother` (EMA + hysteresis), `StabilityMonitor` (phase correlation / frame difference / blur), `compute_baseline_config()`. |
| `parksense/annotate.py` | OpenCV frame annotation: outlined/filled bay polygons, state colours, labels, confidence/evidence HUD and camera metadata. |
| `parksense/runtime.py` | `CameraRuntime` worker thread (read → stability → detect → annotate → publish → log) and `RuntimeManager` (one active runtime, start/stop/switch/reload). |
| `parksense/storage.py` | SQLite (WAL) `samples` and `events` tables, retention pruning, trend bucketing, CSV export. |
| `parksense/api.py` | FastAPI application factory, static dashboard, PKLot browser/selection endpoints, presets, baselines, snapshots and exports. |
| `parksense/labeling.py` | `label-template`: samples frames with ROI outlines only and writes an all-`unlabeled` labels file, contact sheet and README. |
| `parksense/evaluation.py` | Offline scoring against labelled frames/images: metrics, confusion matrix, per-bay metrics, JSON + Markdown reports. |
| `parksense/web/` | Dashboard: `index.html`, `styles.css`, `favicon.svg`, and plain scripts including `dataset.js` for public image selection. |

## Request and frame flow

1. `serve` loads `configs/cameras.yaml` into a `ConfigStore` and opens
   `data/parksense.db`. `RuntimeManager` starts a `CameraRuntime` for the active
   camera (CLI `--camera`, otherwise `default_camera`).
2. The worker source loop reads frames (video paced by `source.max_fps`, still
   images processed once) and detects pause/step/seek/restart requests under a
   condition variable.
3. Each frame goes through `StabilityMonitor.update()` (shake, sudden change,
   blur; skipped for stills except blur), then `OccupancyEngine.process()`.
4. For a video without an empty-lot baseline, the first `warmup_frames` frames
   report every bay as `uncertain` while the MOG2 background model learns.
5. The engine produces a `FrameResult` with per-bay state, score, confidence,
   evidence, reason and notes. `draw_annotation()` adds overlays and the HUD.
6. The runtime stores the latest raw frame, annotated JPEG and state snapshot,
   records state-change events and periodic samples in SQLite.
7. The browser polls `/api/state` (about 4 times per second), fetches
   `/api/frame` when the frame identity changes, and calls action endpoints.
   Playback controls and camera switching are server-side so every browser tab
   sees the same state.

`RuntimeManager` owns exactly one active runtime. Switching cameras, saving
ROIs/settings, capturing/deleting a baseline and manual reload all stop the old
worker and start a fresh one (with a fresh baseline load and detector state).

## Detection logic (summary)

Full rationale and tuning guidance are in [`CALIBRATION.md`](CALIBRATION.md) and
[`LIMITATIONS.md`](LIMITATIONS.md).

For each enabled bay the engine rasterises the polygon, erodes it by
`mask_erode_px` (default 3 px) when large enough, and computes:

- **Edge evidence** – Canny edge density inside the mask. With an empty-lot
  baseline it is z-scored against that bay's own baseline mean/σ (with floors)
  so textured asphalt or painted lines do not look like cars. Without a
  baseline a fixed `edge_low..edge_high` scale is used.
- **Reference evidence** – share of pixels differing from the empty-lot
  baseline image after global illumination normalisation (mean/std fit). Only
  available when a baseline image is loaded.
- **MOG2 foreground** – video only. Foreground ratio from OpenCV MOG2 inside
  the bay mask (shadow pixels ignored). It is a **boost only**:

  ```
  fused = base + (1 - base) * min(1, weight_foreground / static_total) * fg_score
  ```

  where `base` is the weighted average of static evidence (edge, and reference
  when a baseline exists). Low foreground alone can never prove a bay is free,
  because a parked car is eventually absorbed by any background model.
  Static evidence scores are combined by weighted average and, when two
  disagree, pulled toward 0.5 by `disagreement_penalty`.

State thresholds: `occupied` at score ≥ `occupied_threshold` (0.62), `free` at
score ≤ `free_threshold` (0.38), otherwise `uncertain`. Confidence is derived
from the margin beyond a threshold (≥ 0.5 for decisive states) and is always
< 0.5 for `uncertain`. Confidence is capped at 0.65 for edge-only evidence and
0.80 for edge + MOG2 without a baseline; warm-up, tiny polygons and instability
cap it at 0.2 and force `uncertain`.

Stills are single-frame estimates with **no temporal smoothing** (clearly noted
in the UI and API payload). Video applies `TemporalSmoother`: an EMA of the
fused score with `alpha` (default 0.35) plus enter/exit hysteresis
(`enter_frames` 4, `exit_frames` 6) and `uncertain_after` frames of persistent
ambiguity. `StabilityMonitor` compares consecutive frames (phase correlation
shift, mean absolute difference, Laplacian blur variance from `blur_min_variance`); an unstable frame forces
every bay to `uncertain` while keeping the raw classification in the payload.

### Why MOG2 is not the primary detector

Background subtraction learns any static object into its background after a
while, so a car parked for minutes becomes "background" and a bay would look
empty. ParkSense therefore uses the static empty-lot baseline and per-bay edge
model as the primary evidence, and uses MOG2 only to boost occupancy confidence
when motion evidence exists.

## Runtime state (`GET /api/state`)

| Area | Fields |
|---|---|
| Camera | `camera` (`id`, `name`, `location`, `synthetic`, `source_type`, `source_path`, `loop`, `max_fps`, `total_bays`, `enabled_bays`, `logging_enabled`, `notes`) |
| Status | `status` (`starting`, `warmup`, `running`, `paused`, `ended`, `error`, `ready`, `unconfigured`), `error`, `error_hint`, `paused`, `ended`, `timestamp`, `generated_at`, `server_time`, `runtime_alive` |
| Position | `frame_index`, `source_time_seconds`, `source` (`width`, `height`, `fps`, `frame_count`, `duration_seconds`, `kind`, `static`, `name`) |
| Results | `occupancy` (`occupied`, `free`, `uncertain`, `total`, `occupancy_pct`, `decisive_pct`), `bays` (`id`, `name`, `state`, `confidence`, `score`, `instant_score`, `raw_state`, state-change `since`, `frames_in_state`, `reason`, `notes`, `evidence` with edge density/score, foreground ratio/score, reference ratio/score and `sources`) |
| Quality | `stability` (`stable`, `shift_px`, `frame_diff`, `blur_variance`, `reason`, `motion_detected`, `blurred`, `static`), `alerts` (list of `{level, message, hint}`) |
| Diagnostics | `processing` (`fps`, `processing_ms`, `resolution`, `mode`, `baseline_used`, `smoothing_active`, `warmup_remaining`), `baseline` (`configured`, `available`, `path`, `resolved_path`, `captured_at`, `error`) |

The UI uses `processing.baseline_used` for the "Baseline active" chip, so a
configured-but-missing or wrong-resolution baseline is not shown as active.

## API endpoints

| Method & path | Purpose |
|---|---|
| `GET /`, `/favicon.ico`, `/static/*` | Dashboard assets (no external CDN or build step). |
| `GET /api/health` | Version, active camera, camera count, config path, data dir. |
| `GET /api/dataset/images?offset=&limit=` | Page through PKLot image records using the Hugging Face dataset viewer. |
| `POST /api/dataset/select` | Retrieve one selected image, cache it locally, and create or update the active still-image camera. |
| `GET /api/cameras` | Camera list with active/running/source/bay/baseline summaries. |
| `POST /api/cameras/switch` | Switch active camera and persist `default_camera`. |
| `GET /api/state?camera_id=` | Current runtime snapshot. Only the active camera is served live; another configured camera returns 409, unknown 404. |
| `GET /api/frame?annotated=1&camera_id=` | Latest JPEG (annotated or raw). 503 when no frame is available/error. |
| `POST /api/control` | `pause`, `resume`, `step`, `seek` (`seconds`), `restart`. Still-image cameras return 400 with an explicit message; invalid actions return 422. |
| `GET /api/config` | Active camera configuration, image size, default camera, warnings. |
| `PUT /api/config/bays` | Validate and save bay polygons; recompute derived data, restart runtime, return warnings and changed/new ids. |
| `PUT /api/config/settings` | Update name/location/notes/source/detection/smoothing/stability/logging. The managed baseline metadata is preserved; invalid or empty updates return 422. |
| `POST /api/config/reload` | Re-read YAML from disk; invalid YAML returns 422 and the running configuration is kept. |
| `POST /api/baseline/capture?force=` | Save the current raw frame as the empty-lot baseline (refuses suspicious occupied frames unless `force=true`). |
| `GET /api/baseline/preview` | Baseline JPEG/PNG preview (404 if none/missing). |
| `POST /api/baseline/upload` | Multipart image upload; decodes, checks size/bays and saves JPEG baseline. |
| `DELETE /api/baseline` | Clear the baseline and restart without a reference. |
| `GET/POST /api/presets`, `POST /api/presets/apply`, `DELETE /api/presets/{filename}` | Save, list, apply and delete ROI presets under `configs/presets/`. |
| `POST /api/snapshot`, `GET /api/snapshots/{filename}` | Save/serve annotated snapshots under `data/snapshots/`. |
| `GET /api/events?camera_id=&limit=` | Recent state-change events (newest first, limit 1–500). |
| `GET /api/trends?camera_id=&hours=&bucket_minutes=` | Bucketed occupancy samples (defaults 24 h, bucket chosen from the range). |
| `GET /api/export/samples.csv`, `/api/export/events.csv` | CSV downloads (`camera_id` defaults to active; `all` exports every camera). |

Errors use `{"detail": "..."}` with human-readable messages; Pydantic
validation errors are flattened to a readable string. Snapshot/preset file
names are validated against path traversal.

## Persistence

| Path | Contents |
|---|---|
| `configs/cameras.yaml` | Cameras, ROIs, settings, baseline metadata. Relative paths resolve from the config folder. The dashboard rewrites the file (comments are not preserved) and keeps the previous version as `cameras.yaml.bak`. |
| `configs/presets/*.json` | Named bay-layout snapshots (`{name, camera_id, created_at, bays}`). |
| `data/parksense.db` (+ `-wal`, `-shm`) | SQLite, WAL mode. `samples(id, camera_id, ts, occupied, free, uncertain, total, occupancy_pct)` and `events(id, camera_id, ts, bay_id, from_state, to_state, score, confidence)`. Timestamps are UTC ISO-8601. Rows older than `--retention-days` (default 30, minimum 1) are pruned when the DB is opened. |
| `data/baselines/` | Captured/uploaded empty-lot baseline JPEGs (`<camera>_<stamp>_capture.jpg` / `_upload.jpg`). |
| `data/snapshots/` | Annotated snapshot JPEGs. |
| `data/logs/parksense.log` | Rotating log file. |
| `data/dataset_cache/` | One selected PKLot image, overwritten on the next selection; gitignored. |

## Frontend structure

The dashboard is plain HTML, CSS and JavaScript with no frontend dependencies
or build step. The Dataset tab makes requests to the local API, which in turn
contacts Hugging Face for PKLot image metadata and the selected image. Scripts
load in order at the end of `index.html` and share one global namespace (`window.PS`):

1. `core.js` – utilities, shared `state`, DOM helpers, API wrapper, toasts,
   camera switch/reload, polling, tab handling, presets, the frame loop.
2. `live.js` – Live tab rendering (frame, occupancy, bay cards, evidence,
   alerts, transport controls, keyboard shortcuts, snapshots).
3. `editor.js` – Canvas ROI editor (select/move/insert/delete vertices, draw
   bay, grid helper, undo/reset, dirty tracking).
4. `calibrate.js` – Settings form, camera form, baseline panel, presets UI.
5. `trends.js` – SVG trend chart, stats, transition table, CSV links.
6. `dataset.js` – PKLot browser and selected-image workflow.
7. `app.js` – Bootstrap (`PS.init()`).

Tabs: **Live**, **Calibrate**, **Dataset**, **Trends**, **Help**. State colours are
consistent everywhere: occupied = red, free = green, uncertain = amber.

## Design choices and trade-offs

- **Python + OpenCV only** for detection keeps deployment simple and works
  offline; no deep-learning weights, GPU or training data are required.
- **Explainable evidence instead of a black box**: every decision exposes edge,
  reference and foreground numbers so an operator can see why a bay is
  uncertain.
- **Local SQLite instead of a time-series database** is enough for one lot at a
  per-camera sampling interval (default 10 s) and keeps the repo portable.
- **One active camera worker** avoids CPU oversubscription and keeps the UI and
  API simple. Multi-camera concurrent processing or analytic zones are stretch
  work.
- **YAML as the single configuration source** makes hand editing and version
  control easy; the dashboard's rewrite normalises comments (documented in the
  file and UI), and `cameras.yaml.bak` is the safety net.
- **No authentication** is implemented because the server binds to localhost by
  default. Exposing it on a network requires a reverse proxy/auth layer.

## Extending ParkSense

- New evidence source: compute a per-bay score in `OccupancyEngine.process()`
  and include it in the static fusion; add tests in `tests/test_detector.py`.
- New camera type: add a `FrameSource` subclass in `sources.py` and extend
  `SourceConfig.type` validation.
- New API capability: add routes in `api.py` and integration tests in
  `tests/test_api.py` using the `api_client` fixture.
- New UI panel: add a tab button/section in `index.html`, a module loaded from
  `index.html`, and register refresh hooks in `core.js`.

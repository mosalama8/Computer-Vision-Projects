# Adding camera views

A "camera" in ParkSense is an entry in `configs/cameras.yaml` with a unique
`id`, a frame source (video file or still image) and its own bay polygons and
settings. The dashboard serves one active camera at a time; you can switch
cameras from the header. Adding a camera is a YAML edit followed by a reload (or
restart) — the dashboard's camera form edits the active camera's source/name,
but new cameras are added in the file so that every setting is explicit.

## 1. Add media

Copy your footage into `data/samples/` (recommended) or anywhere on disk.
Video containers supported by your OpenCV build (commonly `.mp4`/`.avi` with
`mp4v`/`MJPEG`/`avc1` codecs) and still images (`.jpg`, `.png`, `.bmp`, ...) are
accepted. Use an absolute path or a path relative to `configs/cameras.yaml`.

> The repository does not bundle parking-lot media. For the public-dataset
> workflow, choose an image in the dashboard's Dataset tab; only that selected
> image is cached locally.

## 2. Add an entry to `configs/cameras.yaml`

Start from `configs/cameras.example.yaml`, which contains **no bay
coordinates** — ROIs must be drawn on your own frame. Minimal entry:

```yaml
version: 1
default_camera: lot-a-video

cameras:
  - id: lot-a-video          # lowercase letters, digits, '-' or '_' (1-40 chars)
    name: "North lot — camera 1"
    location: "Level 1"
    source:
      type: video            # "video" or "image"
      path: ../data/samples/north_lot.mp4
      loop: true             # video only; stills are always static
      max_fps: 12.0          # playback/processing pace cap (1-60)
    bays: []                 # draw these in Calibrate after starting
    synthetic: false
```

Optional sections (defaults shown):

```yaml
    detection:
      canny_low: 60
      canny_high: 160
      blur_kernel: 5
      mask_erode_px: 3
      edge_low: 0.025
      edge_high: 0.12
      foreground_low: 0.06
      foreground_high: 0.35
      reference_low: 0.03
      reference_high: 0.16
      reference_pixel_threshold: 18
      weight_edge: 0.45
      weight_foreground: 0.30
      weight_reference: 0.25
      occupied_threshold: 0.62
      free_threshold: 0.38
      disagreement_penalty: 0.35
      edge_baseline_sigma: 2.0
      edge_baseline_floor: 0.004
      edge_scale_floor: 0.015
      background_history: 500
      background_var_threshold: 24.0
      background_learning_rate: 0.0005
      warmup_frames: 8
      illumination_normalize: true
      min_bay_area_px: 400
      baseline:
        path: null
        bays: {}
    smoothing:          # video only
      alpha: 0.35
      enter_frames: 4
      exit_frames: 6
      uncertain_after: 3
    stability:
      enabled: true
      analysis_width: 320
      max_shift_px: 1.5
      max_frame_diff: 0.08
      unstable_frames: 3
      blur_min_variance: 18.0
    logging:
      enabled: true
      sample_interval_seconds: 10.0
```

Rules enforced by validation (with readable errors):

- Camera `id` values are unique and lowercase; `default_camera` must match one
  of them (or be `null` only when `cameras: []`).
- Bay `id`s are unique per camera and match `^[A-Za-z0-9][A-Za-z0-9_-]{0,23}$`;
  polygons need at least 3 finite, non-negative `[x, y]` points and area ≥ 16
  (the API additionally enforces `min_bay_area_px` and frame bounds).
- Thresholds must be ordered (`canny_low < canny_high`, `edge_low < edge_high`,
  etc.), `free_threshold < occupied_threshold` with a gap of at least 0.04, and
  `blur_kernel` must be odd. Unknown keys are rejected (no silent typos).
- `smoothing`, `stability`, `detection`, `logging` values must be in range; see
  [`CALIBRATION.md`](CALIBRATION.md) for what each controls.

## 3. Reload and draw ROIs

If the server is already running, press **Reload config** in the dashboard
header (or `curl -X POST http://127.0.0.1:8000/api/config/reload`). Invalid YAML
returns 422 and the running configuration is left untouched. Otherwise restart
`python -m parksense serve`.

Then:

1. Select the new camera from the header camera menu (this persists
   `default_camera`).
2. Go to **Calibrate**, pause on a good frame and draw the bays using the
   editor or grid helper. **Save ROIs** writes them back to the YAML.
3. Capture/upload an empty-lot baseline for this camera.
4. Run `python -m parksense check` to confirm all sources, baselines and
   polygons are valid.

Each camera has independent ROIs, baseline, thresholds and logging; history
(samples, events, CSV, trends) is stored per camera id.

## 4. Add a still-image camera

Set `source.type: image` and point `path` at a photo. Stills are processed once
(no playback controls or smoothing; the API returns 400 for pause/resume/seek).
They are useful for testing, periodic snapshots dropped into a folder (reload
to pick up a replaced image), or a single calibration frame. For live occupancy
use a video source.

## 5. Multiple cameras in practice

- Only the active camera runs. Switching camera stops the current worker and
  starts the selected one, resetting temporal state (the first frames after a
  switch are `uncertain` until hysteresis settles; stills have no smoothing).
- For multi-camera deployments, configure each view as its own entry and switch
  when needed; per-camera history is retained in the same SQLite database and
  `camera_id=all` CSV exports include every camera.
- If the same physical scene is covered by overlapping cameras, do not add
  their bay counts together without de-duplicating shared bays.
- Exposing the server beyond localhost is not recommended without adding
  authentication and TLS at a reverse proxy.

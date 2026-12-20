# Calibration and ROI guide

ParkSense is calibrated per camera: you define bay polygons, capture an
empty-lot baseline, watch the Live tab, and adjust only if justified. The
defaults are starting points, not claimed optimal values.

## 1. Choose a clean frame

1. Start the dashboard (`python -m parksense serve`) and open
   <http://127.0.0.1:8000/>.
2. Select the camera from the header (or add cameras as described in
   [`ADDING_CAMERAS.md`](ADDING_CAMERAS.md)).
3. On the Live tab, pause the video on a representative daytime frame. For a
   still-image camera the frame is static.

A good calibration frame has all target bays clearly visible, little glare,
and no large vehicle or pedestrian covering bay boundaries.

## 2. Draw bay polygons (Calibrate tab)

Open **Calibrate**. The canvas shows the active frame; the polygon tool and its
controls are in the editor bar.

| Action | Control |
|---|---|
| Select a bay | Click it on the canvas or in the bay list. |
| Move a vertex | Drag a corner handle. |
| Insert a vertex | Double-click an edge (between two existing handles). |
| Delete a vertex | Select it and press `Delete` / `Backspace` (a bay always keeps at least 3 vertices). |
| Move a whole bay | Drag inside the polygon body. |
| Draw a new bay | **Draw bay**, then click each corner; close by clicking the first point again or pressing `Enter`. `Esc` cancels. |
| Several bays quickly | **Grid helper**: click the four outer corners of a bay block (top-left → top-right → bottom-right → bottom-left), choose rows/columns/gap (default gap fraction 0.06), then **Generate bays**. A perspective quad is subdivided bilinearly; bays can then be moved/resized individually. |
| Duplicate / delete | Use the editor buttons for the selected bay. |
| Undo drafts | **Reset** discards unsaved canvas edits. |

Practical rules:

- Fit polygons **inside** the painted bay lines. The detector erodes the mask
  by `mask_erode_px` (default 3 px) and ignores the boundary, which reduces
  lane paint, shadows and neighbouring vehicle leakage.
- Keep bays **non-overlapping**. Saving warns when two polygons overlap by more
  than 25% IoU because a vehicle near the boundary can be counted twice.
- Bays must be fully inside the frame and larger than
  `detection.min_bay_area_px` (default 400 px² for the active camera). Tiny
  polygons are rejected by the API, and at runtime polygons below the threshold
  are reported as `uncertain` with a size reason.
- Bay ids are 1–24 characters (`A-Z`, `a-z`, `0-9`, `-`, `_`), unique per
  camera. Disabled bays are kept in YAML but not evaluated.
- Use the pause/step/seek controls on the Live tab to inspect arrival and
  departure moments while placing polygons.

Press **Save ROIs**. ParkSense validates geometry, rewrites
`configs/cameras.yaml` (previous file kept as `cameras.yaml.bak`), restarts the
camera runtime and recomputes baseline statistics. The previous ROIs remain on
disk if validation fails.

## 3. Capture an empty-lot baseline

The baseline is a photo of the **same camera view** with **no vehicles,
people or movable objects** in the bays. It calibrates each bay's edge density
and enables reference-difference evidence; it is the single largest accuracy
improvement.

In Calibrate → **Empty-lot baseline**:

- **Capture current frame** saves the current raw frame as
  `data/baselines/<camera>_<timestamp>_capture.jpg`. If predictions already
  show occupied bays you are asked to confirm, because an occupied frame is a
  bad baseline. `POST /api/baseline/capture?force=true` bypasses the prompt.
- **Upload baseline** accepts a JPEG/PNG/WebP/BMP empty-lot image. It must
  decode, be at least 64×64, and have all current bay polygons inside it.
- **Delete baseline** removes the reference and restarts the runtime in
  no-baseline mode.

After saving, the runtime restarts with the new baseline and the Live badge
changes to **Baseline active** (`processing.baseline_used: true`). Per-bay
statistics are always recomputed from the baseline image at startup and are
displayed for information; YAML-stored per-bay stats are not trusted.

Use a baseline with the same resolution and lighting conditions as normal
operation. If the camera is bumped, zoomed, refocused, or the lot markings
change, capture a new baseline.

## 4. Tune detection settings only when needed

All settings are under **Detection settings** in Calibrate and saved with
**Save settings** (runtime restarts; the baseline is preserved). Open **Help →
Evidence** in the dashboard to interpret scores while watching Live.

| Setting | Default | Meaning |
|---|---|---|
| `blur_kernel` | 5 | Odd Gaussian blur kernel before Canny (reduces sensor noise). |
| `canny_low`, `canny_high` | 60, 160 | Canny hysteresis thresholds for edge density. |
| `mask_erode_px` | 3 | Erosion of each bay mask before scoring. |
| `edge_low`, `edge_high` | 0.025, 0.12 | Raw edge-density range mapped to 0..1 when there is **no baseline**. |
| `edge_baseline_sigma` | 2.0 | Baseline-relative z-score scale for edge evidence. |
| `edge_baseline_floor`, `edge_scale_floor` | 0.004, 0.015 | Floors preventing noise-free baselines from making tiny changes look huge. |
| `reference_pixel_threshold` | 18 | Per-pixel absolute difference counted as changed after illumination normalisation. |
| `reference_low`, `reference_high` | 0.03, 0.16 | Changed-pixel ratio range mapped to 0..1. |
| `foreground_low`, `foreground_high` | 0.06, 0.35 | MOG2 foreground ratio range mapped to 0..1 (video only). |
| `weight_edge`, `weight_reference`, `weight_foreground` | 0.45, 0.25, 0.30 | Relative evidence weights. Reference is ignored when no baseline image is loaded. MOG2 only boosts; its weight is normalised against the static weights. |
| `disagreement_penalty` | 0.35 | When edge and reference disagree (spread = max − min of their scores), the static score is pulled toward 0.5 by `1 − penalty × spread`. |
| `occupied_threshold`, `free_threshold` | 0.62, 0.38 | Fused-score thresholds; scores between them are `uncertain`. Must satisfy `free < occupied` and a gap of at least 0.04. |
| `background_history`, `background_var_threshold`, `background_learning_rate` | 500, 24.0, 0.0005 | MOG2 parameters. The low learning rate lets MOG2 help detect newly arrived cars without absorbing parked cars too quickly. |
| `warmup_frames` | 8 | Video frames reported `uncertain` while MOG2 warms up **only when no baseline image is loaded**. |
| `illumination_normalize` | true | Global mean/std normalisation between frame and baseline for reference evidence. |
| `min_bay_area_px` | 400 | Bays smaller than this are rejected on save / forced `uncertain` at runtime. |

Other tabs in Calibrate:

- **Smoothing (video only)**: `alpha` (EMA factor, default 0.35),
  `enter_frames` (4), `exit_frames` (6), `uncertain_after` (3). Higher values
  reduce flicker but add latency. Still images never use smoothing.
- **Stability**: `enabled`, `analysis_width` (320), `max_shift_px` (1.5),
  `max_frame_diff` (0.08), `unstable_frames` (3), `blur_min_variance` (18).
  Unstable frames force every bay to `uncertain` until stable again.
- **Logging**: `enabled`, `sample_interval_seconds` (default 10, allowed 1–3600).
  Events are recorded on every state change; samples at the configured interval.
- **Source / camera**: name, location, notes, source path, loop, max FPS.
  Changing the source restarts the camera and may invalidate the baseline.

## 5. Save and reuse ROI layouts (presets)

ROI presets store the current camera's bay layout under `configs/presets/` as
JSON. Save with a descriptive name (e.g. `north-lot-summer`). Applying a preset
replaces the active camera's bays (validated like Save ROIs) and restarts the
runtime. Delete removes the preset file. Presets are useful before/after a
camera adjustment, for seasonal layouts, or for reusing a layout in another
scene; they never store predictions or baselines.

## 6. Calibration checklist

- [ ] Every bay is outlined tightly inside its painted lines.
- [ ] No overlapping bays; `configs/cameras.yaml.bak` exists after the first UI save.
- [ ] An empty-lot baseline is captured from the same view and resolution.
- [ ] On Live, parked cars read `occupied` with high confidence, empty bays read
      `free`, and only genuinely ambiguous bays read `uncertain`.
- [ ] Staying on a parked-car frame for 30–60 s does not make the bay flip to
      `free` or `uncertain` (MOG2 absorption check).
- [ ] A car arriving in and leaving a bay flips the state after the enter/exit
      frame counts; a single stray frame does not flip a committed state.
- [ ] JSON overlay looks correct (labels readable, not overlapping the HUD).
- [ ] Collect labels and score with the evaluation tool before claiming any
      accuracy on your own footage.

## Recalibrate when

- The camera moves, is bumped, zoomed or its resolution changes (check
  `processing.image_size` vs baseline `image_size`).
- Parking markings are repainted, roadworks or construction appear, or the
  view is permanently altered (new signage, trimmed trees, parked trucks).
- Lighting changes enough that repeated `uncertain` states appear (sunset,
  street lights on, glare); capture a baseline for that condition and switch
  presets/settings, or accept reduced confidence.
- After any config edit, run `python -m parksense check` to catch missing
  media, missing baselines and out-of-frame polygons.

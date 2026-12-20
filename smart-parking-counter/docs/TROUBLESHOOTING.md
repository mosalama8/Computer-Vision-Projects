# Troubleshooting

Start with the built-in checks. They validate the YAML, media paths, bay
geometry, source resolution and baseline configuration without starting the
server:

```bash
python -m parksense check
python -m parksense check --strict   # also exit non-zero on warnings
```

In the dashboard, the **Live** tab shows alerts and the **Calibrate** tab shows
configuration warnings. Every API error is JSON `{"detail": "readable message"}`.

## Setup and startup

| Symptom | Cause and fix |
|---|---|
| `No module named parksense` or `No module named fastapi` | Run commands from the repository root with the virtual environment active (or call `.venv\Scripts\python.exe -m parksense ...` / `.venv/bin/python -m parksense ...`). Install dependencies with `pip install -r requirements.txt`. |
| `No module named pytest` | Install dev tools: `pip install -r requirements-dev.txt`. |
| `Address already in use` / port 8000 busy | Stop the other process or choose another port: `python -m parksense serve --port 8010`. |
| Dashboard opens with no camera configured | This is the expected first-run state. Open the Dataset tab and select a PKLot image; ParkSense creates the first still-image camera automatically. |
| `check` reports unknown YAML keys or a validation error | Fix the named field. Unknown keys are rejected on purpose so typos are not silently ignored. See `docs/ADDING_CAMERAS.md` for valid ranges and ordering. |
| Dashboard edits seem to lose YAML comments | Expected: the dashboard rewrites `configs/cameras.yaml` and does not preserve comments. Keep documentation comments in `configs/cameras.example.yaml`; the previous file is kept as `configs/cameras.yaml.bak`. |
| Bad hand edit broke the config while the server is running | Fix the YAML and press **Reload config** (or restart `serve`). A failed reload returns 422 and keeps the previously loaded configuration running. |

## Media, frames and playback

| Symptom | Cause and fix |
|---|---|
| `Source media does not exist` | The `source.path` entry is missing or relative to the wrong folder. Relative paths resolve from the folder containing `cameras.yaml`, not from your shell's current folder. |
| `Video not found`, `file is empty` or `Could not open video ... unsupported codec` | The path is wrong, the file is 0 bytes, or OpenCV cannot decode the container/codec. Re-encode as H.264 MP4 or MJPEG AVI (for example with ffmpeg) and check it plays outside ParkSense. |
| `Video opened but contains no decodable frames` | The container opened but no frame could be decoded. Re-encode the clip or try another file. |
| `Could not decode image ... use JPEG, PNG or BMP` | Use a normal 8-bit colour JPEG/PNG/BMP photo; CMYK, 16-bit or corrupt files may fail. Images smaller than 64×48 are rejected. |
| Camera status becomes `error`; `/api/frame` returns 503 | Look at the `error`, `error_hint` and `alerts` fields in `/api/state` or the alert list on **Live**. Fix the source/baseline and restart or reload. |
| Still-image camera shows playback buttons disabled / API returns 400 | Stills are static single-frame estimates: pause, resume, step, seek and restart are video-only. Replace the image file and reload config to refresh a still camera. |
| Video plays too fast, too slow or feels laggy | `source.max_fps` caps processing pace; set it to the camera's fps or lower. Very high-resolution sources cost more CPU per frame; use a smaller resolution or lower fps. |
| Video reached the end | Set `source.loop: true` to repeat, or click **Restart** to seek back to the beginning. |
| Frame counter or labels feel frozen | Check the status (`paused`, `ended`, `error`, `warmup`). Resume playback or restart. Also check whether another browser tab switched cameras — server-side controls are shared. |
| Preview shows the wrong scene after replacing a file | The runtime keeps the opened capture/image until restarted or reloaded. Press **Reload config**, save settings, or restart the server. |

## Detection and calibration

| Symptom | Cause and fix |
|---|---|
| First frames after startup, camera switch or ROI edit are all `uncertain` | Expected. Warm-up (no baseline) and hysteresis need several consistent frames. Wait for the state to settle; still images have no smoothing. |
| All bays are `uncertain`, confidence ≤ 0.2, reason mentions warming up | No baseline is loaded, so MOG2 is warming up for `warmup_frames` (default 8) frames. Wait, or capture an empty-lot baseline to remove warm-up. |
| Many bays stay `uncertain` with a motion/shift/blur reason | Camera shake, vibration, a bumped camera, a passing person/vehicle filling the frame, or out-of-focus footage triggered `StabilityMonitor`. Wait for stability, mount the camera rigidly, fix focus/exposure, or inspect the stability fields. A permanent shift needs recalibration. |
| Parked cars read `occupied` at first, then turn `free` or `uncertain` over time | There is no baseline (or a bad one), so the detector is relying on weaker evidence and MOG2 eventually absorbs the parked car. Capture a genuine empty-lot baseline from the same view and resolution; MOG2 is only a boost in ParkSense and low foreground never forces `free`. |
| A visible car reads `free` with low confidence | Edge/reference evidence is missing (low contrast, blur, glare, car colour close to asphalt) or the polygon is loose/offset. Check the per-bay evidence bars, tighten the ROI inside painted lines and recapture a same-view baseline. |
| Adjacent bays flip together or one car is counted twice | Polygons overlap or extend into the aisle, or a large vehicle spills over the lines. Saving warns when IoU > 25%. Shrink polygons inside the bay markings. |
| Shadows, headlights, sunset or wet ground cause false occupied/uncertain | Classical edge and difference cues react to sharp shadow edges and glare; global normalisation only removes smooth brightness changes. Inspect evidence, prefer diffuse light, or keep a condition-specific baseline/settings profile. Do not expect one calibration to fit day and night equally well. |
| A passing vehicle in the aisle changes a bay | Its path overlaps a bay mask long enough to pass the frame thresholds, or the polygon includes part of the aisle. Keep ROIs strictly inside bays; in video, check `enter_frames`/`exit_frames`. A single frame in a still image has no smoothing and can catch a vehicle mid-crossing. |
| Saving ROIs fails with 422 | The message names the problem: fewer than 3 points, duplicate bay id, polygon outside the frame, bay area below `min_bay_area_px`, invalid coordinates or threshold ordering. Fix the highlighted ROI/setting and save again. The old configuration stays on disk. |
| `No parking bays` warning | The camera has no enabled polygons. Draw at least one bay in **Calibrate** and save. |

## Baselines

| Symptom | Cause and fix |
|---|---|
| Badge says baseline is configured but not aligned with runtime | The file is missing, unreadable, or its resolution differs from the current frame (`baseline.available` vs `processing.baseline_used`; `check` and the Calibrate warning explain which). Fix `detection.baseline.path`, or capture/upload a new baseline at the current resolution. |
| **Capture current frame** returns 409 about occupied bays | ParkSense refuses to save a frame that currently shows occupied bays because that makes a poor empty-lot reference. Pause on a genuinely empty frame and retry, or confirm in the UI to force it if you are certain. |
| Baseline upload fails with 409 / 413 / 422 | 409: no bays are saved yet. 413: file exceeds 20 MB. 422: empty or undecodable image, too small, or one of the scene's bays lies outside the uploaded image. |
| **Delete baseline** does not clear a warning immediately | Wait for the runtime restart; the UI refreshes after the action. Run `check` or reload if the YAML was edited by hand. |
| Capturing an "empty" baseline still gives poor results | Something movable was in the bays, or the view/resolution/focus differs from normal operation. Capture a new baseline under the conditions you want to detect (same camera position, same resolution) and delete the bad capture. |

## Logging, trends and exports

| Symptom | Cause and fix |
|---|---|
| Trends tab is empty | Samples are written every `logging.sample_interval_seconds` only while the camera is actively running (not paused/error) and `logging.enabled` is true. Fresh databases also need a sample before a chart appears. Switching camera resets the trend to that camera's history. |
| CSV downloads empty or contain only headers | No rows have been logged for the requested camera/time range. Check `camera_id`: omitted means the active camera, `all` means every camera. |
| Need a clean history | Stop the server and delete `data/parksense.db`, `data/parksense.db-wal`, `data/parksense.db-shm`; the database is recreated on the next start. Existing snapshots, baselines and YAML are unaffected. |
| Database or snapshot folder grows over time | Samples/events older than `--retention-days` (default 30) are pruned when the database opens. Snapshots are never auto-deleted; remove `data/snapshots/*.jpg` manually. |
| Trend timestamps look shifted | All stored timestamps are UTC ISO-8601. The chart displays local browser time. |

## Evaluation and labelling

| Symptom | Cause and fix |
|---|---|
| `unknown camera id` / camera id mismatch error | The `camera_id` inside the labels file must match the `--camera` being evaluated. This prevents scoring labels from one view against another. |
| `unknown label value` / invalid labels file | Only `occupied`, `free` (case-insensitive) and skip values `unlabeled`, `ignore`, `ignored`, `unknown`, empty are accepted for bays. Fix the named value. |
| Labels point at frames beyond the video | The evaluator skips them with a warning and records it in the report; check `frame_index` (zero-based sequential decode) or `timestamp` (seconds, converted with the source FPS). |
| Evaluation reports many `uncertain` results | That is measured behaviour, not a tool failure: coverage drops and strict accuracy counts them as wrong. Inspect evidence live, or calibrate a baseline and separate tuning set before re-scoring held-out labels. |
| `label-template` output folder already has files | The helper overwrites only the files it owns (`labels.json`, `README.md`, `contact_sheet.jpg`, `frames/*`); other files in the folder are kept. Choose a new `--out` for a separate dataset. |

## Browser and network

| Symptom | Cause and fix |
|---|---|
| Dataset tab cannot load images | The public image browser needs an internet connection to reach Hugging Face. Check the connection and retry; the rest of the local dashboard can still load. |
| Page loads unstyled or stale after an update | Hard-refresh the browser (Ctrl+F5). The UI is plain static HTML/CSS/JS served by FastAPI; no frontend CDN is used. |
| Address works locally but not from another machine | The default bind is localhost only, by design (there is no authentication or TLS). Do not expose it to an untrusted network without a reverse proxy that adds authentication and TLS. |
| Port/host must change | `python -m parksense serve --host 127.0.0.1 --port 8010`. |
| Browser tab throttles polling in the background | Expected; polling pauses while the tab is hidden and resumes when visible. The camera worker itself keeps running server-side. |

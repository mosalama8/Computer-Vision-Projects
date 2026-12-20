# Limitations, failure cases and robustness

ParkSense is an explainable classical computer-vision prototype, not an
enforcement-grade or safety-critical system. The design goal is to be **honest
about uncertainty**: when evidence is poor it reports `uncertain` rather than a
confident guess, and it caps confidence when no empty-lot baseline is loaded.
It cannot, however, know when a wrong answer is confidently wrong.

## No real-world accuracy claim

No measured real-world accuracy results are included in this repository.
The Dataset tab retrieves real parking-lot images from PKLot, but selecting a
real image does not itself validate detector accuracy. Report metrics only
when they have been compared against independently checked labels. See
[`EVALUATION.md`](EVALUATION.md) for the evaluation protocol.

## Failure cases and how ParkSense behaves

| Situation | What happens | What to do |
|---|---|---|
| **Shadows across bays** (buildings, trees, passing clouds) | Edge density and reference difference can rise where the shadow edge crosses a bay. Global illumination normalisation removes uniform brightness changes, not sharp local shadow edges. A moving cloud shadow may affect several bays at once. | Prefer diffuse light or capture a baseline for the dominant lighting condition; inspect evidence; treat unstable or low-confidence readings as uncertain. |
| **Lighting extremes** (glare, headlights, sunset, night, rain/snow on lens) | Canny edges and pixel differences can saturate or vanish; contrast falls; reference normalisation may amplify noise. Bays may read `uncertain` or be wrong. | Recalibrate/recapture a baseline for that condition, adjust thresholds with a separate tuning set, keep bays out of glare, or accept lower confidence. |
| **Camera movement / bump / wind shake** | `StabilityMonitor` detects phase-correlation shift, sudden frame difference or blur and forces **all** bays to `uncertain` (low confidence, reason such as "Camera movement detected") until frames are stable again. A permanent view shift is not corrected automatically because the baseline image no longer matches. | Mount the camera rigidly. Re-draw ROIs and recapture the baseline after any permanent move. Check `stability` and `baseline` fields/alerts. |
| **Out-of-focus or blurred frames** | Laplacian variance below `blur_min_variance` (default 18) forces `uncertain`; reason mentions blur. | Clean lens, fix focus, raise resolution, or lower the threshold only if your camera legitimately produces low-variance frames. |
| **Occlusion** (trucks, vans, pedestrians, poles, foliage) | A vehicle larger than its bay spills into neighbours and may make an adjacent free bay look occupied; a bay hidden behind a truck or tree may read wrong if the occlusion is static for a long time. The detector has no object-level reasoning about what is a car. | Keep polygons tight and away from boundaries; choose camera angles with less occlusion; use multiple cameras; verify ambiguous results manually. |
| **Vehicles crossing the aisle / passing through** | A passing car crosses bay polygons only briefly. In video, hysteresis requires several consecutive frames to flip a bay, so brief crossings usually do not change the committed state; still images have no smoothing and can catch a vehicle mid-bay. If a crossing path overlaps a bay for longer than `enter_frames` frames, the bay may temporarily read occupied. | Draw polygons strictly inside bays (not into aisles); tune `enter_frames` with labelled transition data; evaluate settled frames separately from transitions. |
| **Vehicle arriving/leaving (transitions)** | The state changes after `enter_frames`/`exit_frames` consecutive consistent frames and an EMA blend; there is inherent latency and a partial vehicle may briefly sit between thresholds (`uncertain`). No transition-accuracy result is included in this repository. | Expect a short settling delay; tune smoothing on labelled transition frames; do not sample labels inside arrival/departure windows for steady-state metrics. |
| **Overlapping bays / wrong geometry** | If polygons overlap, one vehicle can be counted in two bays. Saving warns when IoU > 0.25 and the warning is shown in the dashboard/CLI check. Polygons outside the frame or below `min_bay_area_px` are rejected on save; tiny polygons at runtime are `uncertain`. | Edit ROIs to be disjoint and tightly inside painted lines; use the Grid helper for regular layouts; check warnings after saving. |
| **Camera perspective / distant bays** | Far-away bays cover few pixels; small cars, compression artefacts and perspective make edge/reference signals weaker. The smallest bays may fall near noise floors or below the minimum area. | Use higher-resolution streams, tighter crops, larger bays or fewer bays per camera; verify per-bay metrics from evaluation. |
| **Unreadable / missing / empty media** | Missing file, empty file or undecodable video/image produces an explicit error: the worker sets `status: error` with a readable `error` and `error_hint`, `/api/frame` returns 503, `/api/config` and `check` report the problem. Corrupt video fails at open/first decoded frame instead of crashing the server. | Fix `source.path`, container/codec or permissions; run `python -m parksense check`. |
| **Ambiguous classifications** | If fused score lies between `free_threshold` and `occupied_threshold`, state is `uncertain` with confidence < 0.5; persistent ambiguity in video becomes `uncertain` after `uncertain_after` frames. Evidence weights and disagreement penalty deliberately pull conflicting edge/reference evidence toward 0.5. | Inspect the evidence bars. Genuine ambiguity (occlusion, glare) should stay uncertain; systematic ambiguity on clearly occupied/free bays means recalibrate ROIs/baseline/thresholds. |
| **Parked car absorbed by background model** | MOG2 eventually learns parked cars as background. ParkSense uses MOG2 as a boost only and relies on edge/reference evidence, so loss of foreground does not by itself mark a bay free. Without any baseline, a dark uniform car may still lose evidence over time; confidence is capped. | Capture and use an empty-lot baseline; avoid running long-term without a baseline for accuracy-critical use. |
| **Missing or mismatched baseline** | Without a baseline image the runtime works edge-only (+ MOG2 for video), confidence caps at 0.65 (edge only) or 0.80 (edge + MOG2), and an alert says no baseline is captured/loaded. A configured but missing/unreadable/wrong-size baseline is reported in `baseline.error`/alerts; `config_warnings` flags missing files and resolution mismatch. | Capture or upload an empty-lot frame with the same view/resolution. Check the Calibrate baseline panel badge and `python -m parksense check`. |
| **Occupied frame captured as "empty" baseline** | Baseline statistics would be wrong and reference evidence degraded. Capture refuses by default when predictions show occupied bays (409, confirmation required in UI); `force=true` overrides. | Confirm the lot is actually empty before forcing; delete and recapture if unsure. |
| **Night / day or seasonal changes** | One static baseline cannot represent both; parked-car reference differences may weaken or shadows may dominate. | Keep separate ROI/condition presets or recapture; consider a dedicated night baseline/camera setting. |
| **Long runs and storage growth** | Samples are logged every `sample_interval_seconds` per active camera; events on state changes. SQLite rows older than retention (default 30 days, pruned at startup) are deleted. Snapshots are kept until you delete them. | Adjust logging interval/disable logging per camera; clean `data/snapshots/` periodically; tune `--retention-days`. |
| **Browser performance** | Frame polling pauses when the tab is hidden; annotation happens server-side at the source resolution. Very high-resolution streams use more CPU per frame. | Limit `source.max_fps`, use reasonable resolution, or pre-scale media. |

## Recalibration triggers

Review calibration when any of these occur:

- `stability` repeatedly reports motion/shift or blur outside expected weather.
- `baseline.available` is false, `baseline.error` is set, or warnings mention
  missing baseline/resolution mismatch.
- Bays that are visibly occupied stay `uncertain` for long periods, or a
  parked car on a static frame flips to `free` (MOG2 absorption / no baseline).
- One vehicle changes two adjacent bays at once (overlap or spill-over).
- The camera is physically moved, refocused, re-zoomed or its resolution
  changes; bay markings are repainted; the scene layout (construction, trees,
  signage) changes permanently.
- Evaluation on held-out labels shows many uncertain predictions or systematic
  false occupied/free patterns.

## Out of scope / future work

Already implemented as stretch features: SQLite occupancy logging, the
occupancy trend chart (24 h default), and CSV exports of samples and events.

Not implemented (good next steps):

- Real-world annotated validation across multiple sites, weather and night
  conditions; publish measured metrics with the protocol in
  [`EVALUATION.md`](EVALUATION.md).
- Concurrent processing of multiple cameras (the current runtime is one active
  worker) and aggregated multi-camera dashboards.
- Optional lightweight vehicle/object detection to reject pedestrians and
  handle partial occlusion, used as an additional explainable evidence source.
- Time-of-day/weather-aware baselines or automatic re-baselining with
  safeguards against learning parked cars as background.
- Authentication/user roles and TLS for deployments beyond localhost.
- Alerting/webhooks (long-term full/empty thresholds), data export to analytics
  warehouses, and retention/rotation of snapshots.
- Camera calibration for perspective normalisation of bay polygons and
  automatic polygon suggestions (assistive only, never silently applied).
- Labelled transition-frame scoring (latency curves) to complement the
  settled-state metrics reported today.
- Packaging as a desktop app or container with a pinned OpenCV wheel for
  environments where `opencv-python-headless` codec support differs.

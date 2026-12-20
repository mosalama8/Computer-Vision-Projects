# Evaluation and labelling protocol

ParkSense includes an offline evaluation tool that measures detector output on
labelled frames. It reports **only measured results** from the labels file you
provide. The repository does not ship evaluation reports or claim real-world accuracy.
All reported results must be generated from manually checked labels for the
selected real parking-lot images.

## Metrics

Given bay-level records with ground truth (`occupied`/`free`) and prediction
(`occupied`/`free`/`uncertain`):

- **Accuracy (decisive predictions only)** = correct / (occupied + free
  predictions). `uncertain` predictions are excluded from the denominator.
  Reported as `null` / `n/a` if there are no decisive predictions.
- **Strict accuracy** = correct / all labels. `uncertain` counts as wrong.
- **Coverage** = decisive predictions / all labels.
- **Uncertain rate** = uncertain predictions / all labels.
- **Per class (occupied, free)**: support, TP, FP, FN, precision
  `TP/(TP+FP)`, recall `TP/(TP+FN)`, F1. A metric with a zero denominator is
  `null` / `n/a` (never silently 100%).
- **Confusion matrix**: rows = ground truth (`occupied`, `free`), columns =
  prediction (`occupied`, `free`, `uncertain`).
- **Per-bay metrics**: the same overall metrics computed for each bay id, plus
  labels count and uncertain predictions.

Accuracy alone hides `uncertain` behaviour, so reports always show decisive
accuracy, strict accuracy, coverage and the full confusion matrix together.
For example, marking every bay `uncertain` yields coverage 0 and strict
accuracy 0 rather than a misleading score.

## Label file formats

Video labels (`kind: "video"`):

```json
{
  "camera_id": "lot-a-video",
  "kind": "video",
  "notes": "Annotator name, date, conditions, label rule.",
  "frames": [
    {"frame_index": 120, "bays": {"A1": "occupied", "A2": "free", "A3": "unlabeled"}}
  ]
}
```

- `frame_index` is zero-based and matches the sequential decode order of the
  camera's video source (the same order the runtime/evaluator uses). A frame
  may alternatively specify `"timestamp": 12.5` seconds; it is converted with
  the video FPS.
- Labels for frames beyond the decoded video are skipped with a warning.
  Duplicate or negative indices, missing indices/timestamps, and invalid label
  values are rejected with clear errors.
- Only labelled bays on listed frames are scored; unlisted frames are skipped.
- Supplying `--kind video` with a camera whose `source.type` is not `video` is
  an error.

Still-image labels (`kind: "images"`):

```json
{
  "camera_id": "lot-a-still",
  "kind": "images",
  "notes": "Annotator name, date.",
  "items": [
    {"image": "still_001.jpg", "bays": {"A1": "free", "A2": "occupied"}}
  ]
}
```

- Relative `image` paths resolve from the labels file's directory; absolute
  paths also work. Missing/undecodable images are skipped with a warning.
- Each image is processed once in single-frame mode with the camera's baseline
  (if loadable). Temporal smoothing is not applicable.
- `camera_id` in the labels must match `--camera` (if present) so labels for
  one view cannot be scored against another.

Allowed bay label values (case-insensitive): `occupied`, `free`, and for
skipping `unlabeled`, `ignore`, `ignored`, `unknown`, or empty. Unknown words
raise a `ValueError` naming the bad value. Labels for bay ids that are unknown
or disabled on that camera are skipped with a warning.

## Collecting labels with `label-template`

The helper never runs the detector on the sampled frames and never pre-fills
predictions:

```bash
python -m parksense label-template --config configs/cameras.yaml --camera my-cam --count 16
# default output: data/validation/<camera>/
# or: --out data/validation/my-cam
```

It writes:

- `frames/frame_XXXXXX.jpg` (video) or `frames/still.jpg` (image): sampled
  frames with **only** ROI outlines and bay IDs drawn.
- `contact_sheet.jpg`: contact sheet of those outline-only frames.
- `labels.json`: every enabled bay set to `"unlabeled"`, plus a notes field.
- `README.md`: labelling instructions and the exact scoring command.

Workflow for honest labels:

1. Choose sampling times **before** looking at detector results. For video,
   `--count 16` spaces samples evenly across the clip. Avoid sampling only
   frames you expect to be easy; include arrivals/departures if you want to
   measure transition latency, or state clearly that you evaluate settled
   states only.
2. Open the guide frames and mark each bay `occupied` or `free` from the image
   alone (check neighbouring frames for moving vehicles). Leave a bay
   `unlabeled` when occlusion, cropping, glare or ambiguity prevents a
   confident human judgement; do not guess.
3. Record annotator name/date and any uncertainty or rule (e.g. "a bay counts
   as occupied once the vehicle is fully inside the lines") in `notes`.
4. Score once with the command printed in the generated README.

## Leakage prevention

Evaluation must measure generalisation, not memorisation of the scored data:

- **Calibration before labels.** Baseline images and thresholds must be chosen
  without looking at the evaluation labels. Do not tune settings per labelled
  frame and then report metrics on the same labels.
- **Separate data for tuning.** If you need to adjust thresholds, collect a
  separate tuning set (or use a disjoint set of frames/clip) and keep the
  evaluation labels untouched until the final run. Record that split in the
  report's `notes`.
- **The label helper is prediction-free.** `label-template` never imports or
  invokes the detector; its frames only show polygons and bay ids, and all
  labels start as `"unlabeled"`.
- **Evaluation is read-only.** `parksense/evaluation.py` never writes
  configuration, baselines or detector state; labels are compared after
  inference. There is no path from label files back into fitting.
- **Audit flag.** Reports include `"labels_used_for_tuning": false` to make the
  expected invariant explicit; it is a declaration of the protocol, not an
  automatic proof — keep your tuning data separate.
- **Hashes for reproducibility.** Reports record `labels_sha256` and timestamps
  so a report can be tied to the exact labels file scored.

## Running the evaluation tool

After selecting a public image, drawing and saving its bay polygons, and
creating a manual label file, run:

```bash
python -m parksense evaluate --config configs/cameras.yaml --camera pklot-public \
  --labels data/validation/pklot-public/labels.json \
  --kind images --out reports/pklot-evaluation.json
```

Options: `--config`, `--camera`, `--labels`, `--out` (writes JSON plus a
Markdown report with the same stem), `--kind {video,images}` and
`--no-smoothing`. Without `--out` the report is printed as JSON.

The evaluator uses the same image/video source and occupancy engine as the
dashboard. It reports warnings for missing baselines or invalid labels and
returns a non-zero exit code on errors.

Also useful:

```bash
python -m parksense check
python -m parksense check --strict
```

## Protocol for evaluating your own camera

1. Calibrate ROIs and baseline without consulting the eventual evaluation
   labels. Run `python -m parksense check`.
2. Use `label-template` to sample frames from media that is representative of
   deployment conditions (different times of day, weather, occupancy levels).
   If you must tune thresholds, split the sampled data into a tuning set and a
   held-out evaluation set and never mix them in a reported score.
3. Label bays from the images only, record who/when/how, and note excluded
   conditions. Keep the raw labels file (with hash) alongside the report.
4. Run `evaluate` once on the held-out labels. Report the complete confusion
   matrix, accuracy (decisive), strict accuracy, coverage and uncertain rate —
   not just the best-looking number. State the dataset size, conditions and
   whether transition frames were included.
5. Re-run only when the model or calibration legitimately changes; version the
   report together with `cameras.yaml` (and the labels hash).

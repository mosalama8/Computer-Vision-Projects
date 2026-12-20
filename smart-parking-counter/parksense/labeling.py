"""Helpers for collecting manually labelled validation data.

``make_label_template`` samples frames, draws *only* the ROI outlines (never
detector predictions, to avoid anchoring the annotator) and writes a label
skeleton where every bay is ``"unlabeled"``.  A human fills in ``occupied`` or
``free`` for each bay in the JSON file.  Unclear bays stay ``unlabeled`` (the
evaluator skips them).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import CameraConfig, load_config
from .io_utils import MediaError, read_image, write_image
from .sources import VideoSource

GUIDE_LINE = (0, 220, 255)  # amber outline, BGR
GUIDE_TEXT = (0, 0, 0)


def _draw_guide(frame: np.ndarray, camera: CameraConfig) -> np.ndarray:
    image = frame.copy()
    height, width = image.shape[:2]
    font_scale = max(0.42, min(0.7, width / 1500.0))
    for bay in camera.bays:
        if not bay.enabled:
            continue
        points = np.round(np.asarray(bay.polygon, dtype=np.float32)).astype(np.int32)
        cv2.polylines(image, [points], True, GUIDE_LINE, 2, cv2.LINE_AA)
        cx = int(points[:, 0].mean())
        cy = int(points[:, 1].mean())
        label = bay.id
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        x0 = max(2, min(cx - text_w // 2, width - text_w - 6))
        y0 = max(text_h + 6, min(cy, height - baseline - 8))
        cv2.rectangle(
            image,
            (x0 - 5, y0 - text_h - 5),
            (x0 + text_w + 5, y0 + baseline + 3),
            (245, 245, 245),
            -1,
        )
        cv2.putText(image, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, font_scale, GUIDE_TEXT, 2, cv2.LINE_AA)
    return image


def _contact_sheet(images: list[tuple[str, np.ndarray]], columns: int = 3, thumb_width: int = 360) -> np.ndarray:
    thumbs: list[np.ndarray] = []
    for label, image in images:
        height, width = image.shape[:2]
        scale = thumb_width / float(width)
        thumb = cv2.resize(image, (thumb_width, max(1, int(round(height * scale)))), interpolation=cv2.INTER_AREA)
        header = 28
        canvas = np.full((thumb.shape[0] + header, thumb_width, 3), 24, dtype=np.uint8)
        canvas[header:, :] = thumb
        cv2.putText(canvas, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
        thumbs.append(canvas)
    if not thumbs:
        return np.zeros((40, 40, 3), dtype=np.uint8)
    cell_h = max(thumb.shape[0] for thumb in thumbs)
    rows = (len(thumbs) + columns - 1) // columns
    sheet = np.full((rows * cell_h, columns * thumb_width, 3), 16, dtype=np.uint8)
    for index, thumb in enumerate(thumbs):
        row, col = divmod(index, columns)
        sheet[row * cell_h : row * cell_h + thumb.shape[0], col * thumb_width : (col + 1) * thumb_width] = thumb
    return sheet


def make_label_template(
    config_path: str | Path,
    camera_id: str,
    count: int = 16,
    out_dir: str | Path | None = None,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    config_file = Path(config_path)
    config = load_config(config_file)
    camera = next((item for item in config.cameras if item.id == camera_id), None)
    if camera is None:
        raise ValueError(f"Unknown camera id '{camera_id}' in {config_file}.")
    if not camera.bays:
        raise ValueError("Camera has no bays. Draw and save the ROI polygons before sampling labels.")
    out = Path(out_dir).resolve() if out_dir else (Path("data/validation") / camera_id).resolve()
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    enabled_ids = [bay.id for bay in camera.bays if bay.enabled]

    guide_images: list[tuple[str, np.ndarray]] = []
    base_notes = (
        "Fill in each bay with 'occupied', 'free', or leave 'unlabeled' when you cannot tell "
        "(occlusion, cut off, glare). Labels were not pre-filled by the detector. "
        "Record the annotator name and date in your notes."
    )

    if camera.source.type == "video":
        from .config import resolve_path

        source_path = resolve_path(config_file, camera.source.path)
        source = VideoSource(source_path, loop=False, expected_fps=camera.source.max_fps)
        try:
            fps = float(source.fps or camera.source.max_fps or 12.0)
            total = int(source.frame_count or 0)
            if total <= 0:
                # Fall back to scanning the video to count frames.
                count_scan = 0
                while True:
                    ok, _ = source.cap.read()
                    if not ok:
                        break
                    count_scan += 1
                total = count_scan
                source.restart()
            if total <= 0:
                raise MediaError(f"Video has no decodable frames: {source_path}")
            wanted = max(1, min(int(count), total))
            indices = sorted({int(round(value)) for value in np.linspace(0, total - 1, wanted)})
            entries: list[dict[str, Any]] = []
            for index in indices:
                source.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = source.cap.read()
                if not ok or frame is None:
                    continue
                guide = _draw_guide(frame, camera)
                relative_image = f"frames/frame_{index:06d}.jpg"
                write_image(out / relative_image, guide, quality=92)
                guide_images.append((f"frame {index}  ·  {index / fps:.2f}s", guide))
                entries.append(
                    {
                        "frame_index": int(index),
                        "timestamp_seconds": round(index / fps, 3),
                        "image": relative_image,
                        "bays": {bay_id: "unlabeled" for bay_id in enabled_ids},
                    }
                )
            if not entries:
                raise MediaError(f"Could not sample frames from {source_path}")
            labels = {
                "camera_id": camera.id,
                "kind": "video",
                "notes": base_notes,
                "frames": entries,
            }
            labels_file = out / "labels.json"
            labels_file.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
            media_note = f"Video: {source_path} (fps {fps:.3f}, sampled {len(entries)} of {total} frames)"
        finally:
            source.release()
    elif camera.source.type == "image":
        from .config import resolve_path

        source_path = resolve_path(config_file, camera.source.path)
        frame = read_image(source_path)
        guide = _draw_guide(frame, camera)
        relative_image = "frames/still.jpg"
        write_image(out / relative_image, guide, quality=92)
        guide_images.append(("still image", guide))
        labels = {
            "camera_id": camera.id,
            "kind": "images",
            "notes": base_notes,
            "items": [
                {
                    "image": relative_image,
                    "source_image": str(source_path),
                    "bays": {bay_id: "unlabeled" for bay_id in enabled_ids},
                }
            ],
        }
        labels_file = out / "labels.json"
        labels_file.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
        media_note = f"Still image: {source_path}"
    else:  # pragma: no cover - schema prevents this
        raise ValueError(f"Unsupported source type: {camera.source.type}")

    sheet = _contact_sheet(guide_images)
    write_image(out / "contact_sheet.jpg", sheet, quality=90)

    readme = f"""# Validation labels for `{camera.id}`

{media_note}

1. Open `contact_sheet.jpg` and the individual images in `frames/` (ROI outlines and
   bay IDs are drawn; no detector predictions are shown).
2. Edit `labels.json`. Replace each bay's `"unlabeled"` with `"occupied"` or `"free"`.
   Leave a bay `"unlabeled"` when it is occluded, cut off, or genuinely ambiguous.
   For video labels, check a few consecutive frames around each sampled frame so
   you label what is actually in the bay, not a vehicle passing through the aisle.
3. Add annotator name/date and any uncertainty to the `notes` field.
4. Score with:

```bash
python -m parksense evaluate --config {Path(config_file).as_posix()} --camera {camera.id} --labels {labels_file.as_posix()} --out reports/{camera.id}_eval.json
```

Important: the empty-lot baseline and all thresholds must be collected/decided
**before** looking at these labels. Do not tune settings per labelled frame and
then report metrics on the same labels.
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    summary = {
        "camera_id": camera.id,
        "out_dir": str(out),
        "labels_path": str(labels_file),
        "contact_sheet": str(out / "contact_sheet.jpg"),
        "sampled": len(guide_images),
        "bays": enabled_ids,
    }
    if verbose:
        print(f"Label template written to {out}")
        print(f"  labels:        {labels_file}")
        print(f"  contact sheet: {out / 'contact_sheet.jpg'}")
        print(f"  sampled:       {len(guide_images)} frame(s); every bay is 'unlabeled' until you fill it in")
        print("  No detector predictions were written into the template.")
    return summary

"""Offline evaluation against manually labelled validation data.

Nothing in this module writes configuration or feeds labels back into the
detector.  Labels are only compared with predictions after processing, which
keeps calibration/evaluation separation simple to audit.

Label file formats
------------------
Video::

    {
      "camera_id": "lot-a",
      "kind": "video",
      "notes": "Manually labelled by ...",
      "frames": [
        {"frame_index": 120, "bays": {"A1": "occupied", "A2": "free"}},
        ...
      ]
    }

Images::

    {
      "camera_id": "lot-a-still",
      "kind": "images",
      "items": [
        {"image": "still_001.jpg", "bays": {"A1": "free", "A2": "occupied"}}
      ]
    }

Use ``"free"`` / ``"occupied"`` for ground truth and ``"unlabeled"`` or
``"ignore"`` for bays you cannot confidently judge (occlusion, cut off, etc.).
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from .config import AppConfig, CameraConfig, load_config, resolve_path
from .detector import OccupancyEngine, StabilityMonitor
from .io_utils import MediaError, read_image
from .sources import VideoSource

UTC = UTC
TRUTH_CLASSES = ("occupied", "free")
PRED_CLASSES = ("occupied", "free", "uncertain")
IGNORE_LABELS = {"unlabeled", "ignore", "ignored", "unknown", ""}


def _ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return round(float(numerator) / float(denominator), 4)


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def binary_metrics(records: Iterable[dict[str, str]]) -> dict[str, Any]:
    """Compute metrics from records with ``truth`` and ``pred`` keys."""
    rows = list(records)
    total = len(rows)
    confusion = {truth: {pred: 0 for pred in PRED_CLASSES} for truth in TRUTH_CLASSES}
    for row in rows:
        truth = row.get("truth")
        pred = row.get("pred")
        if truth not in TRUTH_CLASSES:
            raise ValueError(f"Invalid ground-truth label: {truth!r}")
        if pred not in PRED_CLASSES:
            raise ValueError(f"Invalid prediction label: {pred!r}")
        confusion[truth][pred] += 1

    decisive = sum(confusion[t][p] for t in TRUTH_CLASSES for p in ("occupied", "free"))
    correct_decisive = sum(confusion[t][t] for t in TRUTH_CLASSES)
    strict_correct = correct_decisive
    uncertain = sum(confusion[t]["uncertain"] for t in TRUTH_CLASSES)

    per_class: dict[str, Any] = {}
    for cls in TRUTH_CLASSES:
        tp = confusion[cls][cls]
        fp = sum(confusion[other][cls] for other in TRUTH_CLASSES if other != cls)
        fn = sum(confusion[cls][other] for other in PRED_CLASSES if other != cls)
        support = sum(confusion[cls].values())
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        if precision is not None and recall is not None and (precision + recall) > 0:
            f1 = round(2 * precision * recall / (precision + recall), 4)
        else:
            f1 = 0.0 if (precision is not None and recall is not None) else None
        per_class[cls] = {
            "support": support,
            "predicted_positive_decisive": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return {
        "total_labels": total,
        "decisive_predictions": decisive,
        "correct_decisive": correct_decisive,
        "strict_correct": strict_correct,
        "accuracy_decisive": _ratio(correct_decisive, decisive),
        "accuracy_strict": _ratio(strict_correct, total),
        "coverage": _ratio(decisive, total),
        "uncertain_rate": _ratio(uncertain, total),
        "uncertain_predictions": uncertain,
        "classes": per_class,
        "confusion_matrix": {
            "truth_rows": list(TRUTH_CLASSES),
            "prediction_columns": list(PRED_CLASSES),
            "matrix": [[confusion[t][p] for p in PRED_CLASSES] for t in TRUTH_CLASSES],
        },
    }


def aggregate_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    simplified = [{"truth": row["truth"], "pred": row["pred"]} for row in rows]
    overall = binary_metrics(simplified)

    grouped: OrderedDict[str, list[dict[str, str]]] = OrderedDict()
    for row in rows:
        grouped.setdefault(str(row["bay_id"]), []).append(
            {"truth": row["truth"], "pred": row["pred"]}
        )
    per_bay: dict[str, Any] = {}
    for bay_id in sorted(grouped):
        metrics = binary_metrics(grouped[bay_id])
        per_bay[bay_id] = metrics
    return {"overall": overall, "per_bay": per_bay}


def _normalise_label(value: Any) -> str:
    if value is None:
        return "unlabeled"
    text = str(value).strip().lower()
    if text in IGNORE_LABELS:
        return "unlabeled"
    if text in TRUTH_CLASSES:
        return text
    raise ValueError(
        f"Invalid label {value!r}; use 'occupied', 'free', 'unlabeled' or 'ignore'."
    )


def _load_baseline(camera: CameraConfig, config_path: str | Path, warnings: list[str]):
    path_text = camera.detection.baseline.path
    if not path_text:
        return None
    path = resolve_path(config_path, path_text)
    try:
        return read_image(path)
    except MediaError as exc:
        warnings.append(f"Baseline image could not be loaded, continuing without it: {exc}")
        return None


def _camera_from_config(config_path: str | Path, camera_id: str) -> tuple[AppConfig, CameraConfig]:
    config = load_config(config_path)
    for camera in config.cameras:
        if camera.id == camera_id:
            return config, camera
    raise ValueError(f"Camera id '{camera_id}' is not present in {config_path}")


def evaluate_video(
    camera: CameraConfig,
    config_path: str | Path,
    labels: dict[str, Any],
    *,
    smoothing: bool = True,
    warnings: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the detector sequentially over a video and score labelled frames."""
    warnings = warnings if warnings is not None else []
    if camera.source.type != "video":
        raise ValueError("Video labels require a camera whose source.type is 'video'.")
    source_path = resolve_path(config_path, camera.source.path)
    source = VideoSource(source_path, loop=False, expected_fps=camera.source.max_fps)
    fps = float(source.fps or camera.source.max_fps or 12.0)
    try:
        baseline = _load_baseline(camera, config_path, warnings)
        engine = OccupancyEngine(camera, baseline, mode="video")
        monitor = StabilityMonitor(camera.stability)

        frames = labels.get("frames") or []
        if not isinstance(frames, list) or not frames:
            raise ValueError("Labels file has no 'frames' entries.")
        by_index: dict[int, dict[str, Any]] = {}
        for frame in frames:
            if "frame_index" in frame:
                index = int(frame["frame_index"])
            elif "timestamp" in frame:
                index = int(round(float(frame["timestamp"]) * fps))
            else:
                raise ValueError("Each labelled frame needs 'frame_index' or 'timestamp'.")
            if index < 0:
                raise ValueError(f"Negative frame_index: {index}")
            if index in by_index:
                raise ValueError(f"Duplicate frame_index in labels: {index}")
            by_index[index] = frame
        max_index = max(by_index)
        frame_meta: list[dict[str, Any]] = []
        records: list[dict[str, Any]] = []
        missing_frames: list[int] = []
        processed_index = 0
        while processed_index <= max_index:
            ok, frame = source.cap.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            stability = monitor.update(gray, static=False)
            result = engine.process(
                frame,
                timestamp=f"frame:{processed_index}",
                frame_index=processed_index,
                stability=stability,
                smoothing=smoothing,
            )
            if processed_index in by_index:
                label_frame = by_index[processed_index]
                bay_labels = label_frame.get("bays") or {}
                predicted = {bay.bay_id: bay.state for bay in result.bays}
                frame_meta.append(
                    {
                        "frame_index": processed_index,
                        "timestamp_seconds": round(processed_index / fps, 3),
                        "predicted": predicted,
                        "occupancy": result.occupancy,
                        "stability": result.stability.to_dict(),
                    }
                )
                for bay_id, raw_label in bay_labels.items():
                    truth = _normalise_label(raw_label)
                    if truth == "unlabeled":
                        continue
                    if bay_id not in predicted:
                        warnings.append(
                            f"Label for unknown or disabled bay '{bay_id}' at frame "
                            f"{processed_index} was skipped."
                        )
                        continue
                    records.append(
                        {
                            "bay_id": bay_id,
                            "frame_index": processed_index,
                            "truth": truth,
                            "pred": predicted[bay_id],
                            "score": next(
                                bay.score for bay in result.bays if bay.bay_id == bay_id
                            ),
                        }
                    )
            processed_index += 1

        for index in sorted(by_index):
            if index > processed_index - 1:
                missing_frames.append(index)
        if missing_frames:
            warnings.append(
                f"{len(missing_frames)} labelled frame(s) lie beyond the decoded video "
                f"(last decoded index {processed_index - 1})."
            )
        meta = {
            "media": str(source_path),
            "fps": round(fps, 3),
            "frames_decoded": processed_index,
            "labelled_frames_found": len(frame_meta),
            "labelled_frames_missing": missing_frames,
            "frames": frame_meta,
        }
        return records, meta
    finally:
        source.release()


def evaluate_images(
    camera: CameraConfig,
    config_path: str | Path,
    labels: dict[str, Any],
    labels_path: str | Path,
    *,
    warnings: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    warnings = warnings if warnings is not None else []
    baseline = _load_baseline(camera, config_path, warnings)
    items = labels.get("items") or []
    if not isinstance(items, list) or not items:
        raise ValueError("Image labels file has no 'items' entries.")
    records: list[dict[str, Any]] = []
    frame_meta: list[dict[str, Any]] = []
    base_dir = Path(labels_path).resolve().parent
    for item in items:
        image_name = item.get("image")
        if not image_name:
            raise ValueError("Each image label item needs an 'image' path.")
        image_path = Path(image_name)
        if not image_path.is_absolute():
            image_path = base_dir / image_path
        try:
            frame = read_image(image_path)
        except MediaError as exc:
            warnings.append(f"Skipped labelled image {image_name}: {exc}")
            continue
        engine = OccupancyEngine(camera, baseline, mode="image")
        monitor = StabilityMonitor(camera.stability)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        stability = monitor.update(gray, static=True)
        result = engine.process(
            frame,
            timestamp=f"image:{image_name}",
            frame_index=0,
            stability=stability,
            smoothing=False,
        )
        predicted = {bay.bay_id: bay.state for bay in result.bays}
        frame_meta.append(
            {
                "image": str(image_path),
                "predicted": predicted,
                "occupancy": result.occupancy,
                "stability": result.stability.to_dict(),
            }
        )
        for bay_id, raw_label in (item.get("bays") or {}).items():
            truth = _normalise_label(raw_label)
            if truth == "unlabeled":
                continue
            if bay_id not in predicted:
                warnings.append(
                    f"Label for unknown or disabled bay '{bay_id}' in {image_name} was skipped."
                )
                continue
            records.append(
                {
                    "bay_id": bay_id,
                    "image": str(image_path),
                    "truth": truth,
                    "pred": predicted[bay_id],
                    "score": next(bay.score for bay in result.bays if bay.bay_id == bay_id),
                }
            )
    meta = {
        "images_evaluated": len(frame_meta),
        "items": frame_meta,
    }
    return records, meta


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report_markdown(report: dict[str, Any]) -> str:
    overall = report["metrics"]["overall"]
    lines: list[str] = []
    lines.append(f"# Evaluation report — {report['camera_name']} (`{report['camera_id']}`)")
    lines.append("")
    lines.append(f"Generated: {report['generated_at']}")
    lines.append("")
    if report.get("dataset_notes"):
        lines.append(f"**Dataset notes:** {report['dataset_notes']}")
        lines.append("")
    synthetic = report.get("camera_synthetic")
    if synthetic:
        lines.append(
            "> **Synthetic data warning:** this camera is marked `synthetic: true`. "
            "These numbers validate the processing pipeline only and are **not** a "
            "measurement of real-world parking-lot accuracy."
        )
        lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- Media kind: `{report['kind']}`")
    lines.append(f"- Temporal smoothing: `{report['smoothing']}`")
    lines.append(f"- Labelled frames/images evaluated: {report['frames_evaluated']}")
    lines.append(f"- Bay-level labels scored: {report['bay_labels_evaluated']}")
    lines.append(f"- Baseline used: {report['baseline_used']}")
    lines.append("")
    lines.append("## Overall metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Accuracy (decisive predictions only) | {_fmt(overall['accuracy_decisive'])} |")
    lines.append(f"| Strict accuracy (uncertain counted wrong) | {_fmt(overall['accuracy_strict'])} |")
    lines.append(f"| Coverage (decisive / all labels) | {_fmt(overall['coverage'])} |")
    lines.append(f"| Uncertain rate | {_fmt(overall['uncertain_rate'])} |")
    for cls in TRUTH_CLASSES:
        m = overall["classes"][cls]
        lines.append(
            f"| {cls.title()} precision / recall / F1 (support {m['support']}) | "
            f"{_fmt(m['precision'])} / {_fmt(m['recall'])} / {_fmt(m['f1'])} |"
        )
    lines.append("")
    cm = overall["confusion_matrix"]
    header = "| Ground truth \\ Predicted | " + " | ".join(cm["prediction_columns"]) + " |"
    lines.append("## Confusion matrix")
    lines.append("")
    lines.append(header)
    lines.append("|---|" + "---|" * len(cm["prediction_columns"]))
    for row_label, row in zip(cm["truth_rows"], cm["matrix"], strict=True):
        lines.append(f"| {row_label} | " + " | ".join(str(v) for v in row) + " |")
    lines.append("")
    lines.append("## Per-bay metrics")
    lines.append("")
    lines.append("| Bay | Labels | Accuracy (decisive) | Strict acc. | Coverage | Occupied P / R | Uncertain |")
    lines.append("|---|---|---|---|---|---|---|")
    for bay_id, metrics in report["per_bay"].items():
        occ = metrics["classes"]["occupied"]
        lines.append(
            f"| {bay_id} | {metrics['total_labels']} | {_fmt(metrics['accuracy_decisive'])} | "
            f"{_fmt(metrics['accuracy_strict'])} | {_fmt(metrics['coverage'])} | "
            f"{_fmt(occ['precision'])} / {_fmt(occ['recall'])} | {metrics['uncertain_predictions']} |"
        )
    lines.append("")
    if report.get("warnings"):
        lines.append("## Warnings")
        lines.append("")
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
        lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append(report["reproduce_command"])
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    config_path: str | Path,
    camera_id: str,
    labels_path: str | Path,
    out_path: str | Path | None = None,
    *,
    smoothing: bool = True,
    kind: str | None = None,
    reproduce_command: str | None = None,
) -> dict[str, Any]:
    config_path = Path(config_path)
    labels_path = Path(labels_path)
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    label_camera = labels.get("camera_id")
    if label_camera and label_camera != camera_id:
        raise ValueError(
            f"Labels file is for camera '{label_camera}', not '{camera_id}'. "
            "Use the matching camera id or split the labels per camera."
        )
    _, camera = _camera_from_config(config_path, camera_id)
    warnings: list[str] = []
    kind = (kind or labels.get("kind") or "").lower()
    if not kind:
        kind = "images" if camera.source.type == "image" else "video"
    if kind == "video":
        records, meta = evaluate_video(camera, config_path, labels, smoothing=smoothing, warnings=warnings)
        smoothing_label = "on" if smoothing else "off"
    elif kind == "images":
        if camera.source.type != "image":
            raise ValueError("Image labels require a camera whose source.type is 'image'.")
        records, meta = evaluate_images(camera, config_path, labels, labels_path, warnings=warnings)
        smoothing_label = "not applicable (still images)"
    else:
        raise ValueError(f"Unknown label kind '{kind}'; expected 'video' or 'images'.")
    if not records:
        raise ValueError(
            "No labelled bay predictions could be scored. Check that labels cover enabled bays "
            "and that the media decoded correctly."
        )
    aggregated = aggregate_records(records)
    baseline_used = bool(
        camera.detection.baseline.path
        and not any("Baseline image could not be loaded" in w for w in warnings)
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "camera_id": camera.id,
        "camera_name": camera.name,
        "camera_synthetic": bool(camera.synthetic),
        "labels_path": str(labels_path.resolve()),
        "labels_sha256": None,
        "dataset_notes": labels.get("notes"),
        "kind": kind,
        "smoothing": smoothing_label,
        "baseline_used": baseline_used,
        "frames_evaluated": len(meta.get("frames", meta.get("items", []))),
        "bay_labels_evaluated": len(records),
        "metrics": aggregated,
        "confusion_matrix": aggregated["overall"]["confusion_matrix"],
        "per_bay": aggregated["per_bay"],
        "details": meta,
        "warnings": warnings,
        "labels_used_for_tuning": False,
        "reproduce_command": reproduce_command
        or (
            f"python -m parksense evaluate --config {config_path.as_posix()} "
            f"--camera {camera_id} --labels {labels_path.as_posix()}"
            + ("" if smoothing else " --no-smoothing")
            + (f" --out {Path(out_path).as_posix()}" if out_path else "")
        ),
    }
    import hashlib

    report["labels_sha256"] = hashlib.sha256(labels_path.read_bytes()).hexdigest()

    if out_path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        markdown_path = out.with_suffix(".md")
        markdown_path.write_text(report_markdown(report), encoding="utf-8")
    return report


def find_label_bays(camera: CameraConfig) -> list[str]:
    return [bay.id for bay in camera.bays if bay.enabled]

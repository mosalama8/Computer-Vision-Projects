"""Camera runtime worker and multi-camera manager.

One background worker owns the active camera: it reads frames, runs the
detector, annotates the frame, records events/samples and serves the latest
result.  The FastAPI layer only reads snapshots of that state, which keeps
request handlers fast and thread-safe.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .annotate import draw_annotation
from .config import (
    CameraConfig,
    ConfigStore,
    iso_now,
    resolve_path,
    utc_now,
)
from .detector import (
    FrameResult,
    OccupancyEngine,
    StabilityMonitor,
    StabilityResult,
)
from .io_utils import MediaError, encode_jpeg, read_image
from .sources import FrameSource, make_source
from .storage import Storage

UTC = UTC
LOGGER = logging.getLogger("parksense.runtime")

EMPTY_OCCUPANCY = {
    "occupied": 0,
    "free": 0,
    "uncertain": 0,
    "total": 0,
    "occupancy_pct": 0.0,
    "decisive_pct": 0.0,
}


class CameraRuntime:
    def __init__(
        self,
        camera: CameraConfig,
        config_path: str | Path,
        storage: Storage,
        logger: logging.Logger | None = None,
    ):
        self.camera = camera
        self.config_path = Path(config_path)
        self.storage = storage
        self.logger = logger or LOGGER

        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._stop = False
        self._paused = False
        self._pending_restart = False
        self._pending_step = False
        self._pending_seek: float | None = None

        self._state_lock = threading.RLock()
        self._source: FrameSource | None = None
        self._source_info: dict[str, Any] = {}
        self._engine: OccupancyEngine | None = None
        self._stability: StabilityMonitor | None = None
        self._polygons: dict[str, list[list[float]]] = {}

        self._latest_result: FrameResult | None = None
        self._latest_raw: np.ndarray | None = None
        self._latest_jpeg: bytes | None = None
        self._latest_at: str | None = None

        self._frame_index = 0
        self._source_time = 0.0
        self._ended = False
        self._error: str | None = None
        self._error_hint: str | None = None
        self._baseline_error: str | None = None
        self._fps: float | None = None
        self._last_process_monotonic: float | None = None
        self._previous_states: dict[str, str] = {}
        self._last_sample_monotonic: float | None = None

        self._static = camera.source.type == "image"

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop = False
        self._thread = threading.Thread(
            target=self._run,
            name=f"parksense-{self.camera.id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        source = self._source
        if source is not None and hasattr(source, "release"):
            try:
                source.release()  # type: ignore[attr-defined]
            except Exception:
                pass

    def is_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # ---------------------------------------------------------------- controls
    def pause(self) -> None:
        with self._cond:
            self._paused = True
            self._last_process_monotonic = None
            self._cond.notify_all()

    def resume(self) -> None:
        with self._cond:
            self._paused = False
            self._last_process_monotonic = None
            self._cond.notify_all()

    def restart(self, play: bool = True) -> None:
        with self._cond:
            self._pending_restart = True
            self._pending_step = False
            self._pending_seek = None
            self._paused = not play
            self._last_process_monotonic = None
            self._cond.notify_all()

    def step(self) -> bool:
        with self._cond:
            if not self._paused:
                return False
            self._pending_step = True
            self._last_process_monotonic = None
            self._cond.notify_all()
            return True

    def seek(self, seconds: float) -> None:
        with self._cond:
            self._pending_seek = max(0.0, float(seconds))
            self._last_process_monotonic = None
            self._cond.notify_all()

    # ------------------------------------------------------------------- thread
    def _run(self) -> None:
        source: FrameSource | None = None
        try:
            source = make_source(self.camera.source, self.config_path)
            self._source = source
            self._static = source.is_static
            with self._state_lock:
                self._source_info = source.info()
                self._baseline_error = None
            baseline = self._load_baseline()
            mode = "image" if source.is_static else "video"
            engine = OccupancyEngine(self.camera, baseline, mode=mode)  # type: ignore[arg-type]
            stability = StabilityMonitor(self.camera.stability)
            polygons = {
                bay.id: [list(point) for point in bay.polygon]
                for bay in self.camera.bays
                if bay.enabled
            }
            with self._state_lock:
                self._engine = engine
                self._stability = stability
                self._polygons = polygons
                self._source_info = source.info()

            if source.is_static:
                self._process_once(static=True)
                with self._cond:
                    self._paused = True

            interval = 1.0 / max(1.0, float(self.camera.source.max_fps))
            while True:
                with self._cond:
                    while (
                        not self._stop
                        and not self._pending_restart
                        and self._pending_seek is None
                        and self._paused
                        and not self._pending_step
                    ):
                        self._cond.wait(timeout=0.5)
                    if self._stop:
                        break
                    restart = self._pending_restart
                    self._pending_restart = False
                    step = self._pending_step
                    self._pending_step = False
                    seek_to = self._pending_seek
                    self._pending_seek = None
                    paused = self._paused

                if restart:
                    self._do_restart(source)
                    if source.is_static:
                        self._process_once(static=True)
                        with self._cond:
                            self._paused = True
                        continue
                    if self._paused:
                        continue
                    paused = False

                if seek_to is not None:
                    self._do_seek(source, seek_to)
                    self._process_once()
                    continue

                if source.is_static:
                    if step:
                        self._process_once(static=True)
                    with self._cond:
                        self._paused = True
                    continue

                if paused and not step:
                    continue

                began = time.perf_counter()
                frame = source.read()
                if frame is None:
                    self._set_ended()
                    break
                self._process_once(frame=frame)
                if step:
                    continue
                elapsed = time.perf_counter() - began
                wait_for = interval - elapsed
                if wait_for > 0:
                    with self._cond:
                        self._cond.wait(timeout=wait_for)

        except MediaError as exc:
            self._set_error(str(exc), "Check source.path, the file format and camera permissions.")
            self.logger.error("Media error for camera %s: %s", self.camera.id, exc)
        except Exception as exc:  # pragma: no cover - defensive worker boundary
            self.logger.exception("Unexpected runtime error for camera %s", self.camera.id)
            self._set_error(
                f"Unexpected processing error: {exc}",
                "See data/logs/parksense.log for the traceback, then restart the camera.",
            )
        finally:
            if source is not None and hasattr(source, "release"):
                try:
                    source.release()  # type: ignore[attr-defined]
                except Exception:
                    pass

    def _load_baseline(self) -> np.ndarray | None:
        baseline = self.camera.detection.baseline
        if not baseline.path:
            return None
        try:
            path = resolve_path(self.config_path, baseline.path)
            return read_image(path)
        except MediaError as exc:
            with self._state_lock:
                self._baseline_error = str(exc)
            self.logger.warning("Baseline unavailable for %s: %s", self.camera.id, exc)
            return None

    def _do_restart(self, source: FrameSource) -> None:
        try:
            source.restart()
        except Exception:
            self.logger.exception("Source restart failed; recreating is required")
        if self._engine is not None:
            self._engine.reset()
        if self._stability is not None:
            self._stability.reset()
        with self._state_lock:
            self._frame_index = 0
            self._source_time = 0.0
            self._ended = False
            self._error = None
            self._error_hint = None
            self._previous_states = {}
            self._last_sample_monotonic = None
            self._fps = None
            self._last_process_monotonic = None

    def _do_seek(self, source: FrameSource, seconds: float) -> None:
        if hasattr(source, "seek"):
            try:
                source.seek(seconds)  # type: ignore[attr-defined]
            except Exception:
                self.logger.exception("Seek failed for camera %s", self.camera.id)
        fps = float(self._source_info.get("fps", 12.0) or 12.0)
        index = int(round(seconds * fps))
        if self._engine is not None:
            self._engine.reset()
        if self._stability is not None:
            self._stability.reset()
        with self._state_lock:
            self._frame_index = index
            self._source_time = seconds
            self._ended = False
            self._previous_states = {}
            self._last_process_monotonic = None

    def _set_error(self, message: str, hint: str | None = None) -> None:
        with self._state_lock:
            self._error = message
            self._error_hint = hint

    def _set_ended(self) -> None:
        with self._state_lock:
            self._ended = True
        with self._cond:
            self._paused = True

    def _process_once(self, frame: np.ndarray | None = None, static: bool = False) -> bool:
        source = self._source
        engine = self._engine
        stability_monitor = self._stability
        if source is None or engine is None or stability_monitor is None:
            return False
        if frame is None:
            frame = source.read()
            if frame is None:
                self._set_ended()
                return False
        frame_index = self._frame_index
        fps = float(self._source_info.get("fps", 12.0) or 12.0)
        source_time = 0.0 if static else frame_index / fps
        timestamp = utc_now().isoformat(timespec="milliseconds")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        stability = stability_monitor.update(gray, static=static or source.is_static)
        result = engine.process(
            frame,
            timestamp=timestamp,
            frame_index=frame_index,
            stability=stability,
            smoothing=True,
        )
        polygons = self._polygons
        annotated = draw_annotation(
            frame,
            result,
            polygons,
            camera_name=self.camera.name,
            synthetic=self.camera.synthetic,
            show_hud=True,
        )
        annotated_jpeg = encode_jpeg(annotated, quality=86)

        now_mono = time.perf_counter()
        with self._state_lock:
            prev_time = self._last_process_monotonic
            if prev_time is not None:
                delta = now_mono - prev_time
                if 0.0 < delta < 10.0:
                    instant = 1.0 / delta
                    self._fps = instant if self._fps is None else 0.85 * self._fps + 0.15 * instant
            self._last_process_monotonic = now_mono
            self._latest_result = result
            self._latest_raw = frame.copy()
            self._latest_jpeg = annotated_jpeg
            self._latest_at = timestamp
            self._frame_index = frame_index + 1
            self._source_time = source_time
            self._ended = False

            previous = self._previous_states
            for bay in result.bays:
                old = previous.get(bay.bay_id)
                if old is not None and old != bay.state:
                    try:
                        self.storage.record_event(
                            self.camera.id,
                            bay.bay_id,
                            old,
                            bay.state,
                            round(float(bay.score), 4),
                            round(float(bay.confidence), 4),
                        )
                    except Exception:
                        self.logger.exception("Could not record bay event")
                    self.logger.info(
                        "event camera=%s bay=%s %s->%s score=%.2f conf=%.2f",
                        self.camera.id,
                        bay.bay_id,
                        old,
                        bay.state,
                        bay.score,
                        bay.confidence,
                    )
                previous[bay.bay_id] = bay.state

            if self.camera.logging.enabled:
                interval = max(1.0, float(self.camera.logging.sample_interval_seconds))
                if (
                    self._last_sample_monotonic is None
                    or (now_mono - self._last_sample_monotonic) >= interval
                ):
                    try:
                        self.storage.record_sample(
                            self.camera.id,
                            result.occupancy,
                            timestamp=datetime.now(UTC),
                        )
                        self._last_sample_monotonic = now_mono
                    except Exception:
                        self.logger.exception("Could not record occupancy sample")
        return True

    # --------------------------------------------------------------- snapshots
    def get_frame(self, annotated: bool = True) -> bytes | None:
        with self._state_lock:
            if annotated:
                return self._latest_jpeg
            if self._latest_raw is None:
                return None
            return encode_jpeg(self._latest_raw, quality=92)

    def latest_raw_frame(self) -> np.ndarray | None:
        with self._state_lock:
            return None if self._latest_raw is None else self._latest_raw.copy()

    def latest_annotated_jpeg(self) -> bytes | None:
        with self._state_lock:
            return self._latest_jpeg

    # ------------------------------------------------------------------- state
    def state(self) -> dict[str, Any]:
        with self._state_lock:
            result = self._latest_result
            error = self._error
            error_hint = self._error_hint
            ended = self._ended
            paused_flag = self._paused
            static = self._static
            source_info = dict(self._source_info)
            fps = self._fps
            frame_index = self._frame_index
            source_time = self._source_time
            baseline_error = self._baseline_error
            baseline_cfg = self.camera.detection.baseline

        if error:
            status = "error"
        elif ended:
            status = "ended"
        elif result is None:
            status = "starting"
        elif static:
            status = "ready"
        elif paused_flag:
            status = "paused"
        else:
            status = "running"

        baseline_path = None
        baseline_exists = False
        if baseline_cfg.path:
            baseline_path = str(resolve_path(self.config_path, baseline_cfg.path))
            baseline_exists = Path(baseline_path).exists()

        occupancy = dict(result.occupancy) if result else dict(EMPTY_OCCUPANCY)
        stability = (
            result.stability.to_dict()
            if result
            else StabilityResult(stable=True, static=static).to_dict()
        )
        processing = {
            "fps": round(fps, 2) if fps else 0.0,
            "processing_ms": round(result.processing_ms, 2) if result else 0.0,
            "resolution": list(result.image_size) if result else [source_info.get("width", 0), source_info.get("height", 0)],
            "mode": result.mode if result else ("image" if static else "video"),
            "baseline_used": bool(result.baseline_used) if result else False,
            "smoothing_active": bool(result.smoothing_active) if result else False,
            "warmup_remaining": int(result.warmup_remaining) if result else 0,
        }
        baseline = {
            "configured": bool(baseline_cfg.path),
            "available": baseline_exists,
            "path": baseline_cfg.path,
            "resolved_path": baseline_path,
            "captured_at": baseline_cfg.captured_at.isoformat() if baseline_cfg.captured_at else None,
            "error": baseline_error,
        }

        alerts: list[dict[str, str]] = []
        if error:
            alerts.append({"level": "error", "message": error, "hint": error_hint or ""})
        if baseline_error:
            alerts.append(
                {
                    "level": "warning",
                    "message": f"Baseline image could not be loaded: {baseline_error}",
                    "hint": "Re-capture the empty-lot baseline or fix the path.",
                }
            )
        elif baseline_cfg.path and not baseline_exists:
            alerts.append(
                {
                    "level": "warning",
                    "message": "The configured baseline image file is missing.",
                    "hint": "Open Calibrate → Baseline and re-capture it.",
                }
            )
        enabled_bays = [bay for bay in self.camera.bays if bay.enabled]
        if not enabled_bays and status not in {"error", "starting"}:
            alerts.append(
                {
                    "level": "warning",
                    "message": "No enabled parking bays are configured.",
                    "hint": "Open Calibrate to draw bay polygons, then save.",
                }
            )
        if result is not None:
            if result.stability.motion_detected:
                alerts.append(
                    {
                        "level": "warning",
                        "message": "Camera movement detected — all bays are marked uncertain.",
                        "hint": "Check the mount, then stabilise the camera. Recalibrate if the view shifted.",
                    }
                )
            elif result.stability.blurred:
                alerts.append(
                    {
                        "level": "warning",
                        "message": "The frame looks blurred or out of focus.",
                        "hint": "Clean the lens / check focus. Results are marked uncertain until fixed.",
                    }
                )
            if (
                enabled_bays
                and not result.baseline_used
                and not baseline_error
                and not baseline_cfg.path
            ):
                alerts.append(
                    {
                        "level": "info",
                        "message": "No empty-lot baseline is captured.",
                        "hint": "For reliable video detection, pause on an empty lot and capture a baseline in Calibrate.",
                    }
                )
            stability_meta = source_info.get("kind") == "video" and baseline_cfg.image_size
            if (
                stability_meta
                and result.image_size
                and baseline_cfg.image_size
                and tuple(baseline_cfg.image_size) != tuple(result.image_size)
            ):
                alerts.append(
                    {
                        "level": "warning",
                        "message": "Baseline resolution differs from the video frame.",
                        "hint": "Re-capture the baseline at the camera's native resolution.",
                    }
                )
        if ended:
            alerts.append(
                {
                    "level": "info",
                    "message": "The video reached the end.",
                    "hint": "Press Restart or enable loop for this camera in the configuration.",
                }
            )

        return {
            "camera": {
                "id": self.camera.id,
                "name": self.camera.name,
                "location": self.camera.location,
                "synthetic": self.camera.synthetic,
                "source_type": self.camera.source.type,
                "source_path": self.camera.source.path,
                "loop": self.camera.source.loop,
                "max_fps": self.camera.source.max_fps,
                "total_bays": len(self.camera.bays),
                "enabled_bays": len(enabled_bays),
                "logging_enabled": self.camera.logging.enabled,
                "notes": self.camera.notes,
            },
            "status": status,
            "error": error,
            "error_hint": error_hint,
            "paused": bool(paused_flag) and not static,
            "ended": bool(ended),
            "timestamp": result.timestamp if result else None,
            "frame_index": int(frame_index),
            "source_time_seconds": round(float(source_time), 3),
            "source": source_info,
            "occupancy": occupancy,
            "bays": [bay.to_dict() for bay in result.bays] if result else [],
            "stability": stability,
            "processing": processing,
            "baseline": baseline,
            "alerts": alerts,
            "runtime_alive": self.is_alive(),
            "generated_at": iso_now(),
            "server_time": utc_now().isoformat(timespec="seconds"),
        }


class RuntimeManager:
    """Owns the single active camera runtime and swaps it when needed."""

    def __init__(
        self,
        store: ConfigStore,
        storage: Storage,
        active_camera: str | None = None,
        logger: logging.Logger | None = None,
    ):
        self.store = store
        self.storage = storage
        self.logger = logger or LOGGER
        self._lock = threading.RLock()
        self._runtime: CameraRuntime | None = None
        self._active_id: str | None = None
        config = store.config
        ids = [camera.id for camera in config.cameras]
        if active_camera and active_camera in ids:
            self._active_id = active_camera
        elif config.default_camera and config.default_camera in ids:
            self._active_id = config.default_camera
        elif ids:
            self._active_id = ids[0]

    @property
    def active_camera_id(self) -> str | None:
        with self._lock:
            return self._active_id

    def start(self) -> None:
        with self._lock:
            self._start_locked()

    def _start_locked(self) -> None:
        if self._active_id is None:
            self._runtime = None
            return
        try:
            camera = self.store.get_camera(self._active_id)
        except KeyError:
            ids = [camera.id for camera in self.store.config.cameras]
            self._active_id = ids[0] if ids else None
            if self._active_id is None:
                self._runtime = None
                return
            camera = self.store.get_camera(self._active_id)
        self._runtime = CameraRuntime(camera, self.store.path, self.storage, self.logger)
        self._runtime.start()

    def _stop_locked(self) -> None:
        if self._runtime is not None:
            self._runtime.stop()
            self._runtime = None

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def switch(self, camera_id: str) -> None:
        with self._lock:
            camera = self.store.get_camera(camera_id)  # raises KeyError for unknown ids
            _ = camera
            self._stop_locked()
            self._active_id = camera_id
            try:
                self.store.set_default_camera(camera_id)
            except Exception:
                self.logger.exception("Could not persist default camera")
            self._start_locked()

    def reload_active(self) -> None:
        with self._lock:
            self._stop_locked()
            self._start_locked()

    def reload_from_disk(self) -> None:
        with self._lock:
            try:
                config = self.store.reload()
            except Exception:
                raise
            ids = [camera.id for camera in config.cameras]
            if self._active_id not in ids:
                if config.default_camera in ids:
                    self._active_id = config.default_camera
                else:
                    self._active_id = ids[0] if ids else None
            self._stop_locked()
            self._start_locked()

    def runtime(self, camera_id: str | None = None) -> CameraRuntime | None:
        with self._lock:
            if camera_id is not None and camera_id != self._active_id:
                return None
            return self._runtime

    def state(self, camera_id: str | None = None) -> dict[str, Any] | None:
        runtime = self.runtime(camera_id)
        if runtime is None:
            return None
        return runtime.state()

    def get_frame(self, annotated: bool = True, camera_id: str | None = None) -> bytes | None:
        runtime = self.runtime(camera_id)
        if runtime is None:
            return None
        return runtime.get_frame(annotated=annotated)

    def capture_baseline(self, camera_id: str | None = None) -> np.ndarray:
        runtime = self.runtime(camera_id)
        if runtime is None:
            raise RuntimeError("No active camera runtime")
        frame = runtime.latest_raw_frame()
        if frame is None:
            raise RuntimeError(
                "No frame is available yet. Wait for the camera to start or fix the media error first."
            )
        return frame

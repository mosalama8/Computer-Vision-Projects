"""FastAPI application and JSON API for the ParkSense dashboard."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from urllib.parse import urlparse

import httpx
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import __version__
from .config import (
    AppConfig,
    BayConfig,
    CameraConfig,
    ConfigError,
    ConfigStore,
    DetectionConfig,
    LoggingConfig,
    SmoothingConfig,
    SourceConfig,
    StabilityConfig,
    camera_summary,
    config_warnings,
    iso_now,
    resolve_path,
    utc_now,
)
from .detector import compute_baseline_config
from .evaluation import run_evaluation  # re-exported for convenience in tests/scripts
from .geometry import polygon_area
from .io_utils import write_image
from .runtime import EMPTY_OCCUPANCY, RuntimeManager
from .storage import Storage

UTC = UTC
LOGGER = logging.getLogger("parksense.api")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
PRESET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,39}$")
SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
PRESET_FILENAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}\.json$")

# Re-exported so `from parksense.api import run_evaluation` keeps working.
__all__ = ["create_app", "run_evaluation"]


# ----------------------------------------------------------------- request models
class ControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["pause", "resume", "restart", "step", "seek"]
    seconds: float | None = Field(default=None, ge=0.0)


class SwitchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera_id: str = Field(min_length=1, max_length=40)


class BaysUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bays: list[BayConfig]


class SettingsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, min_length=1, max_length=100)
    location: str | None = Field(default=None, max_length=120)
    notes: str | None = Field(default=None, max_length=500)
    source: SourceConfig | None = None
    detection: DetectionConfig | None = None
    smoothing: SmoothingConfig | None = None
    stability: StabilityConfig | None = None
    logging: LoggingConfig | None = None


class PresetSaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=40)
    bays: list[BayConfig] | None = None


class PresetApplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=40)


class DatasetSelectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row_index: int = Field(ge=0, le=20000)


# ----------------------------------------------------------------------- helpers
def _format_validation(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error.get("loc", ()))
        message = str(error.get("msg", "invalid value"))
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts) or "Invalid configuration"


def _rebuild_camera(camera: CameraConfig, **updates: Any) -> CameraConfig:
    data = camera.model_dump(mode="python")
    data.update(updates)
    return CameraConfig.model_validate(data)


def _camera_or_404(store: ConfigStore, camera_id: str) -> CameraConfig:
    try:
        return store.get_camera(camera_id)
    except KeyError:
        raise HTTPException(
            status_code=404, detail=f"Unknown camera id: '{camera_id}'."
        ) from None


def _active_camera(manager: RuntimeManager) -> CameraConfig:
    camera_id = manager.active_camera_id
    if not camera_id:
        raise HTTPException(
            status_code=409,
            detail="No camera is configured yet. Select a public image in the Dataset tab or add a camera to configs/cameras.yaml.",
        )
    return _camera_or_404(manager.store, camera_id)


def _resolution(manager: RuntimeManager) -> tuple[int, int] | None:
    state = manager.state()
    if not state:
        return None
    resolution = state.get("processing", {}).get("resolution") or []
    if len(resolution) == 2 and int(resolution[0]) > 0 and int(resolution[1]) > 0:
        return int(resolution[0]), int(resolution[1])
    return None


def _validate_bays(
    bays: list[BayConfig],
    min_area: int,
    image_size: tuple[int, int] | None,
) -> None:
    issues: list[str] = []
    if len(bays) > 200:
        issues.append("A camera can have at most 200 bays.")
    seen: set[str] = set()
    for bay in bays:
        if bay.id in seen:
            issues.append(f"Duplicate bay id '{bay.id}'.")
        seen.add(bay.id)
        area = polygon_area(bay.polygon)
        if area < min_area:
            issues.append(
                f"Bay {bay.id} is only {area:.0f} px²; the configured minimum is {min_area} px²."
            )
        if image_size is not None:
            width, height = image_size
            if any(
                x > width + 0.5 or y > height + 0.5 or x < 0 or y < 0 for x, y in bay.polygon
            ):
                issues.append(f"Bay {bay.id} has points outside the {width}x{height} frame.")
    if issues:
        raise HTTPException(status_code=422, detail=" ".join(issues))


def _camera_warnings(manager: RuntimeManager, camera_id: str, image_size: tuple[int, int] | None = None) -> list[dict[str, str]]:
    size = image_size if image_size is not None else _resolution(manager)
    return manager.store.warnings(image_size=size, camera_id=camera_id)


def _unconfigured_state() -> dict[str, Any]:
    return {
        "status": "unconfigured",
        "camera": None,
        "error": None,
        "error_hint": None,
        "paused": False,
        "ended": False,
        "occupancy": dict(EMPTY_OCCUPANCY),
        "bays": [],
        "stability": {"stable": True, "static": False, "reason": None},
        "processing": {},
        "baseline": {"configured": False, "available": False},
        "alerts": [
            {
                "level": "error",
                "message": "No cameras are configured yet.",
                "hint": "Open the Dataset tab to choose a real public PKLot image and create your first camera.",
            }
        ],
        "source": {},
        "generated_at": iso_now(),
    }


def _preset_dir(store: ConfigStore) -> Path:
    directory = store.path.parent / "presets"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _preset_slug(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned[:40] or "preset"


def _safe_camera_or_all(manager: RuntimeManager, camera_id: str | None) -> str | None:
    """Resolve optional camera_id query: None -> active, 'all' -> None."""
    if camera_id:
        if camera_id == "all":
            return None
        _camera_or_404(manager.store, camera_id)
        return camera_id
    active = manager.active_camera_id
    if not active:
        raise HTTPException(status_code=409, detail="No active camera is configured.")
    return active


# --------------------------------------------------------------------------- app
def create_app(
    config_path: str | Path = "configs/cameras.yaml",
    data_dir: str | Path = "data",
    db_path: str | Path | None = None,
    active_camera: str | None = None,
    retention_days: int = 30,
    logger: logging.Logger | None = None,
) -> FastAPI:
    config_file = Path(config_path).resolve()
    data_directory = Path(data_dir).resolve()
    data_directory.mkdir(parents=True, exist_ok=True)
    (data_directory / "baselines").mkdir(parents=True, exist_ok=True)
    (data_directory / "snapshots").mkdir(parents=True, exist_ok=True)
    database_path = Path(db_path).resolve() if db_path else data_directory / "parksense.db"
    log = logger or LOGGER

    store = ConfigStore(config_file)
    storage = Storage(database_path, retention_days=retention_days)
    manager = RuntimeManager(store, storage, active_camera=active_camera, logger=logging.getLogger("parksense.runtime"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.started_at = time.time()
        manager.start()
        log.info("ParkSense %s started with config %s", __version__, config_file)
        try:
            yield
        finally:
            manager.stop()
            storage.close()
            log.info("ParkSense stopped")

    app = FastAPI(
        title="ParkSense",
        version=__version__,
        description="Explainable local smart parking occupancy counter",
        lifespan=lifespan,
    )
    app.state.manager = manager
    app.state.store = store
    app.state.storage = storage
    app.state.data_dir = data_directory
    app.state.config_path = config_file
    app.state.started_at = time.time()

    web_dir = Path(__file__).resolve().parent / "web"
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(_request, exc: RequestValidationError):
        messages: list[str] = []
        for error in exc.errors():
            location = ".".join(str(item) for item in error.get("loc", ()) if item != "body")
            message = str(error.get("msg", "invalid value"))
            messages.append(f"{location}: {message}" if location else message)
        return JSONResponse(
            status_code=422,
            content={"detail": "Invalid request — " + "; ".join(messages)},
        )

    # ----------------------------------------------------------- public dataset
    HF_DATASET_ID = "Voxel51/PKLot"
    HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"

    async def _pklot_rows(offset: int, length: int) -> tuple[list[dict[str, Any]], int]:
        params = {
            "dataset": HF_DATASET_ID,
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": length,
        }
        try:
            async with httpx.AsyncClient(timeout=35.0, follow_redirects=True) as client:
                response = await client.get(HF_ROWS_URL, params=params)
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("PKLot dataset request failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="The PKLot public dataset is temporarily unavailable. Check your internet connection and try again.",
            ) from exc

        image_features = [
            feature.get("name")
            for feature in payload.get("features", [])
            if isinstance(feature.get("type"), dict)
            and feature["type"].get("_type") == "Image"
        ]
        if not image_features:
            raise HTTPException(
                status_code=502,
                detail="Hugging Face did not return an image column for PKLot. The dataset viewer format may have changed.",
            )
        image_key = image_features[0]
        results: list[dict[str, Any]] = []
        for item in payload.get("rows", []):
            row = item.get("row", {})
            image_value = row.get(image_key)
            if not isinstance(image_value, dict) or not image_value.get("src"):
                continue
            results.append({
                "row_index": int(item.get("row_idx", offset)),
                "image_url": image_value["src"],
                "width": image_value.get("width"),
                "height": image_value.get("height"),
            })
        return results, int(payload.get("num_rows_total", 12417))

    @app.get("/api/dataset/images")
    async def list_public_dataset_images(
        offset: int = Query(default=0, ge=0, le=20000),
        limit: int = Query(default=12, ge=1, le=24),
    ):
        images, total = await _pklot_rows(offset, limit)
        return {
            "dataset": HF_DATASET_ID,
            "title": "PKLot public parking-lot images",
            "license": "CC BY 4.0",
            "source_url": "https://huggingface.co/datasets/Voxel51/PKLot",
            "offset": offset,
            "limit": limit,
            "total": total,
            "images": images,
        }

    @app.post("/api/dataset/select")
    async def select_public_dataset_image(payload: DatasetSelectRequest):
        images, _total = await _pklot_rows(payload.row_index, 1)
        if not images or images[0]["row_index"] != payload.row_index:
            raise HTTPException(status_code=404, detail="That PKLot image could not be found. Refresh the dataset browser and try another image.")

        image_url = images[0]["image_url"]
        parsed = urlparse(image_url)
        if parsed.scheme != "https" or parsed.hostname != "datasets-server.huggingface.co":
            raise HTTPException(status_code=502, detail="Hugging Face returned an unexpected image URL; the image was not loaded.")
        try:
            async with httpx.AsyncClient(timeout=45.0, follow_redirects=True) as client:
                response = await client.get(image_url)
                response.raise_for_status()
                content = response.content
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=503, detail="The selected dataset image could not be retrieved. Please select it again.") from exc
        if not content or len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="The selected dataset image is empty or exceeds the 20 MB image limit.")
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise HTTPException(status_code=422, detail="The selected dataset item is not a decodable image.")

        # Only the selected image is cached locally. The full dataset remains hosted remotely.
        cache_dir = data_directory / "dataset_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / "pklot_selected.jpg"
        if not cv2.imwrite(str(cache_path), image):
            raise HTTPException(status_code=500, detail="Could not prepare the selected image for processing.")
        try:
            relative_source = os.path.relpath(cache_path, store.path.parent).replace("\\", "/")
        except ValueError:
            relative_source = str(cache_path)

        current = store.config
        camera_id = manager.active_camera_id
        if camera_id:
            old_camera = store.get_camera(camera_id)
            camera_data = old_camera.model_dump(mode="python")
            camera_data["name"] = "PKLot public image"
            camera_data["source"] = {"type": "image", "path": relative_source, "loop": False, "max_fps": 1.0}
            camera_data["bays"] = []
            camera_data["synthetic"] = False
            camera_data["detection"]["baseline"] = {"path": None, "captured_at": None, "image_size": None, "sha256": None, "bays": {}}
            selected_camera = CameraConfig.model_validate(camera_data)
            cameras = [selected_camera if camera.id == camera_id else camera for camera in current.cameras]
        else:
            camera_id = "pklot-public"
            selected_camera = CameraConfig(
                id=camera_id,
                name="PKLot public image",
                source=SourceConfig(type="image", path=relative_source, loop=False, max_fps=1.0),
                bays=[],
                notes="Selected from the public PKLot dataset hosted on Hugging Face.",
            )
            cameras = [*current.cameras, selected_camera]
        updated = AppConfig(version=current.version, default_camera=camera_id, cameras=cameras)
        store.save(updated)
        manager.reload_from_disk()
        return {
            "ok": True,
            "camera_id": camera_id,
            "row_index": payload.row_index,
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "message": "Selected PKLot image loaded. Existing parking-space polygons and baseline were cleared because this is a different image.",
        }

    # ------------------------------------------------------------------ pages
    @app.get("/", include_in_schema=False)
    async def index():
        index_file = web_dir / "index.html"
        if not index_file.exists():
            return JSONResponse(
                status_code=500,
                content={"detail": "Dashboard assets are missing from the installation."},
            )
        return FileResponse(index_file, media_type="text/html", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        icon = web_dir / "favicon.svg"
        if icon.exists():
            return FileResponse(icon, media_type="image/svg+xml")
        return Response(status_code=204)

    # ----------------------------------------------------------------- health
    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "version": __version__,
            "uptime_seconds": round(max(0.0, time.time() - app.state.started_at), 1),
            "active_camera": manager.active_camera_id,
            "camera_count": len(store.config.cameras),
            "config_path": str(config_file),
            "data_dir": str(data_directory),
            "database_path": str(database_path),
        }

    # ---------------------------------------------------------------- cameras
    @app.get("/api/cameras")
    async def list_cameras():
        config = store.config
        active = manager.active_camera_id
        image_size = _resolution(manager)
        warnings = config_warnings(config, store.path, image_size=image_size)
        cameras: list[dict[str, Any]] = []
        for camera in config.cameras:
            summary = camera_summary(camera, store.path)
            summary["active"] = camera.id == active
            runtime = manager.runtime()
            summary["running"] = bool(
                camera.id == active and runtime is not None and runtime.is_alive()
            )
            summary["warnings"] = [w for w in warnings if w.get("camera_id") == camera.id]
            cameras.append(summary)
        return {
            "cameras": cameras,
            "active_camera": active,
            "warnings": warnings,
            "unconfigured": len(cameras) == 0,
            "config_path": str(store.path),
        }

    @app.post("/api/cameras/switch")
    async def switch_camera(payload: SwitchRequest):
        try:
            manager.switch(payload.camera_id)
        except KeyError:
            raise HTTPException(
                status_code=404, detail=f"Unknown camera id: '{payload.camera_id}'."
            ) from None
        return {"ok": True, "active_camera": payload.camera_id, "state": manager.state() or _unconfigured_state()}

    # ------------------------------------------------------------------ state
    @app.get("/api/state")
    async def get_state(camera_id: str | None = None):
        state = manager.state(camera_id)
        if state is None:
            if camera_id:
                _camera_or_404(store, camera_id)
                raise HTTPException(
                    status_code=409,
                    detail=f"Camera '{camera_id}' is not active. Switch to it first.",
                )
            return _unconfigured_state()
        return state

    @app.get("/api/frame")
    async def get_frame(
        camera_id: str | None = None,
        annotated: bool = Query(default=True),
    ):
        if camera_id and camera_id != manager.active_camera_id:
            _camera_or_404(store, camera_id)
            raise HTTPException(
                status_code=409,
                detail=f"Camera '{camera_id}' is not active. Switch to it first.",
            )
        frame = manager.get_frame(annotated=annotated, camera_id=camera_id)
        if frame is None:
            state = manager.state() or _unconfigured_state()
            detail = state.get("error") or "No frame is available yet. Wait for the camera to start."
            raise HTTPException(status_code=503, detail=detail)
        return Response(
            content=frame,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    @app.post("/api/control")
    async def control(payload: ControlRequest):
        _active_camera(manager)
        runtime = manager.runtime()
        if runtime is None:
            raise HTTPException(status_code=503, detail="The camera worker is not running.")
        state = runtime.state()
        static = state.get("source", {}).get("static", False)
        if payload.action == "pause":
            if static:
                raise HTTPException(status_code=400, detail="Still-image mode has no playback to pause.")
            runtime.pause()
        elif payload.action == "resume":
            if static:
                raise HTTPException(status_code=400, detail="Still-image mode has no playback to resume.")
            runtime.resume()
        elif payload.action == "restart":
            runtime.restart(play=True)
        elif payload.action == "step":
            if not runtime.step():
                raise HTTPException(status_code=409, detail="Pause the video before stepping one frame.")
        elif payload.action == "seek":
            if static:
                raise HTTPException(status_code=400, detail="Still-image mode has no timeline to seek.")
            if payload.seconds is None:
                raise HTTPException(status_code=422, detail="Seeking requires 'seconds'.")
            runtime.seek(payload.seconds)
        return {"ok": True, "action": payload.action}

    # ----------------------------------------------------------------- config
    @app.get("/api/config")
    async def get_config():
        camera = _active_camera(manager)
        image_size = _resolution(manager)
        return {
            "path": str(store.path),
            "camera": camera.model_dump(mode="json"),
            "image_size": list(image_size) if image_size else None,
            "warnings": _camera_warnings(manager, camera.id, image_size),
            "default_camera": store.config.default_camera,
        }

    @app.put("/api/config/bays")
    async def update_bays(payload: BaysUpdateRequest):
        camera = _active_camera(manager)
        image_size = _resolution(manager)
        _validate_bays(payload.bays, camera.detection.min_bay_area_px, image_size)
        old_bays = {bay.id: bay for bay in camera.bays}
        new_bays = payload.bays
        try:
            baseline = camera.detection.baseline.model_copy(update={"bays": {}})
            new_detection = camera.detection.model_copy(update={"baseline": baseline})
            new_camera = CameraConfig.model_validate(
                {**camera.model_dump(mode="python"), "bays": [b.model_dump(mode="python") for b in new_bays], "detection": new_detection.model_dump(mode="python")}
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_format_validation(exc)) from exc
        store.replace_camera(new_camera)
        manager.reload_active()
        changed = [bay.id for bay in new_bays if bay.id not in old_bays or old_bays[bay.id].polygon != bay.polygon]
        warnings = _camera_warnings(manager, camera.id, image_size)
        return {
            "ok": True,
            "camera_id": camera.id,
            "bay_count": len(new_bays),
            "changed_or_new": changed,
            "warnings": warnings,
        }

    @app.put("/api/config/settings")
    async def update_settings(payload: SettingsUpdateRequest):
        camera = _active_camera(manager)
        updates: dict[str, Any] = {}
        if payload.name is not None:
            updates["name"] = payload.name
        if payload.location is not None:
            updates["location"] = payload.location
        if payload.notes is not None:
            updates["notes"] = payload.notes
        if payload.source is not None:
            updates["source"] = payload.source.model_dump(mode="python")
        if payload.detection is not None:
            detection_data = payload.detection.model_dump(mode="python")
            # Baseline is managed by the baseline endpoints; keep it intact and
            # drop derived per-bay stats because they are recomputed at runtime.
            preserved = camera.detection.baseline.model_copy(update={"bays": {}}).model_dump(mode="python")
            detection_data["baseline"] = preserved
            updates["detection"] = detection_data
        if payload.smoothing is not None:
            updates["smoothing"] = payload.smoothing.model_dump(mode="python")
        if payload.stability is not None:
            updates["stability"] = payload.stability.model_dump(mode="python")
        if payload.logging is not None:
            updates["logging"] = payload.logging.model_dump(mode="python")
        if not updates:
            raise HTTPException(status_code=422, detail="No settings were provided.")
        try:
            new_camera = _rebuild_camera(camera, **updates)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_format_validation(exc)) from exc
        store.replace_camera(new_camera)
        manager.reload_active()
        warnings = _camera_warnings(manager, camera.id, None)
        return {"ok": True, "camera_id": camera.id, "warnings": warnings, "restarted": True}

    @app.post("/api/config/reload")
    async def reload_config():
        try:
            manager.reload_from_disk()
        except ConfigError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"ok": True, "active_camera": manager.active_camera_id, "state": manager.state() or _unconfigured_state()}

    # --------------------------------------------------------------- baseline
    def _save_baseline(camera: CameraConfig, frame: np.ndarray, tag: str) -> dict[str, Any]:
        if not camera.bays:
            raise HTTPException(
                status_code=409,
                detail="Draw and save at least one parking bay before capturing a baseline.",
            )
        height, width = frame.shape[:2]
        outside = [
            bay.id
            for bay in camera.bays
            if any(x > width + 0.5 or y > height + 0.5 for x, y in bay.polygon)
        ]
        if outside:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Bay polygons {', '.join(outside)} lie outside the {width}x{height} baseline frame. "
                    "Use a baseline with the same resolution as the camera."
                ),
            )
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        filename = f"{camera.id}_{stamp}_{tag}.jpg"
        target = data_directory / "baselines" / filename
        write_image(target, frame, quality=93)
        sha = hashlib.sha256(target.read_bytes()).hexdigest()
        relative = store.to_relative(target)
        baseline = compute_baseline_config(frame, camera, path=relative, sha256=sha)
        try:
            new_detection = camera.detection.model_copy(update={"baseline": baseline})
            new_camera = _rebuild_camera(camera, detection=new_detection.model_dump(mode="python"))
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_format_validation(exc)) from exc
        store.replace_camera(new_camera)
        manager.reload_active()
        return baseline.model_dump(mode="json")

    @app.post("/api/baseline/capture")
    async def capture_baseline(force: bool = Query(default=False)):
        camera = _active_camera(manager)
        runtime = manager.runtime()
        if runtime is None:
            raise HTTPException(status_code=503, detail="The camera worker is not running.")
        frame = runtime.latest_raw_frame()
        if frame is None:
            state = runtime.state()
            raise HTTPException(
                status_code=409,
                detail=state.get("error")
                or "No frame is available yet. Wait for the camera to start, then try again.",
            )
        state = runtime.state()
        occupied = int(state.get("occupancy", {}).get("occupied", 0))
        if occupied > 0 and not force:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"The current frame shows {occupied} occupied bay(s). A baseline must show an "
                    "EMPTY lot. Pause on an empty frame and retry, or capture anyway if you are sure."
                ),
            )
        baseline = _save_baseline(camera, frame, "capture")
        return {
            "ok": True,
            "baseline": baseline,
            "warnings": _camera_warnings(manager, camera.id),
            "using_current_frame": True,
        }

    @app.get("/api/baseline/preview")
    async def baseline_preview():
        camera = _active_camera(manager)
        path_text = camera.detection.baseline.path
        if not path_text:
            raise HTTPException(status_code=404, detail="No baseline image is configured.")
        path = resolve_path(store.path, path_text)
        if not path.exists():
            raise HTTPException(status_code=404, detail="The baseline image file is missing.")
        import mimetypes

        media_type = mimetypes.guess_type(str(path))[0] or "image/jpeg"
        return FileResponse(
            path,
            media_type=media_type,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.post("/api/baseline/upload")
    async def upload_baseline(file: UploadFile = File(...)):
        camera = _active_camera(manager)
        if not camera.bays:
            raise HTTPException(
                status_code=409,
                detail="Draw and save at least one parking bay before uploading a baseline.",
            )
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Baseline image is larger than 20 MB.")
        if not content:
            raise HTTPException(status_code=422, detail="The uploaded baseline file is empty.")
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise HTTPException(
                status_code=422,
                detail="Could not decode the uploaded image. Use a JPEG or PNG photo of the EMPTY parking lot.",
            )
        height, width = image.shape[:2]
        if width < 64 or height < 48:
            raise HTTPException(status_code=422, detail=f"Image is too small ({width}x{height}).")
        baseline = _save_baseline(camera, image, "upload")
        return {
            "ok": True,
            "baseline": baseline,
            "warnings": _camera_warnings(manager, camera.id),
            "filename": file.filename,
        }

    @app.delete("/api/baseline")
    async def delete_baseline():
        camera = _active_camera(manager)
        try:
            from .config import BaselineConfig

            new_camera = _rebuild_camera(
                camera,
                detection=camera.detection.model_copy(
                    update={"baseline": BaselineConfig()}
                ).model_dump(mode="python"),
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_format_validation(exc)) from exc
        store.replace_camera(new_camera)
        manager.reload_active()
        return {"ok": True, "warnings": _camera_warnings(manager, camera.id)}

    # ---------------------------------------------------------------- presets
    @app.get("/api/presets")
    async def list_presets():
        directory = _preset_dir(store)
        presets: list[dict[str, Any]] = []
        for path in sorted(directory.glob("*.json")):
            try:
                import json

                data = json.loads(path.read_text(encoding="utf-8"))
                for raw in data.get("bays", []):
                    BayConfig.model_validate(raw)
                presets.append(
                    {
                        "filename": path.name,
                        "name": data.get("name", path.stem),
                        "camera_id": data.get("camera_id"),
                        "created_at": data.get("created_at"),
                        "bay_count": len(data.get("bays", [])),
                        "image_size": data.get("image_size"),
                    }
                )
            except Exception as exc:
                log.warning("Skipping invalid preset %s: %s", path.name, exc)
        presets.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return {"presets": presets, "directory": str(directory)}

    @app.post("/api/presets")
    async def save_preset(payload: PresetSaveRequest):
        name = payload.name.strip()
        if not PRESET_NAME_RE.match(name):
            raise HTTPException(
                status_code=422,
                detail="Preset name must be 1-40 characters: letters, digits, spaces, '-' or '_'.",
            )
        camera = _active_camera(manager)
        bays = payload.bays if payload.bays is not None else camera.bays
        image_size = _resolution(manager)
        _validate_bays(bays, camera.detection.min_bay_area_px, image_size)
        directory = _preset_dir(store)
        path = directory / f"{_preset_slug(name)}.json"
        import json

        record = {
            "name": name,
            "camera_id": camera.id,
            "created_at": utc_now().isoformat(timespec="seconds"),
            "image_size": list(image_size) if image_size else None,
            "bays": [bay.model_dump(mode="json") for bay in bays],
        }
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return {"ok": True, "filename": path.name, "name": name, "bay_count": len(bays)}

    @app.post("/api/presets/apply")
    async def apply_preset(payload: PresetApplyRequest):
        name = payload.name.strip()
        if not PRESET_NAME_RE.match(name):
            raise HTTPException(status_code=422, detail="Invalid preset name.")
        path = _preset_dir(store) / f"{_preset_slug(name)}.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Preset '{name}' was not found.")
        import json

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            bays = [BayConfig.model_validate(raw) for raw in data.get("bays", [])]
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Preset file is invalid: {exc}") from exc
        if not bays:
            raise HTTPException(status_code=422, detail="Preset contains no bays.")
        camera = _active_camera(manager)
        image_size = _resolution(manager)
        _validate_bays(bays, camera.detection.min_bay_area_px, image_size)
        baseline = camera.detection.baseline.model_copy(update={"bays": {}})
        new_detection = camera.detection.model_copy(update={"baseline": baseline})
        try:
            new_camera = CameraConfig.model_validate(
                {
                    **camera.model_dump(mode="python"),
                    "bays": [bay.model_dump(mode="python") for bay in bays],
                    "detection": new_detection.model_dump(mode="python"),
                }
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_format_validation(exc)) from exc
        store.replace_camera(new_camera)
        manager.reload_active()
        return {
            "ok": True,
            "name": name,
            "bay_count": len(bays),
            "warnings": _camera_warnings(manager, camera.id, image_size),
        }

    @app.delete("/api/presets/{preset_filename}")
    async def delete_preset(preset_filename: str):
        if not PRESET_FILENAME_RE.match(preset_filename):
            raise HTTPException(status_code=422, detail="Invalid preset filename.")
        path = _preset_dir(store) / preset_filename
        if not path.exists():
            raise HTTPException(status_code=404, detail="Preset not found.")
        path.unlink()
        return {"ok": True}

    # -------------------------------------------------------------- snapshots
    @app.post("/api/snapshot")
    async def create_snapshot():
        camera = _active_camera(manager)
        runtime = manager.runtime()
        if runtime is None:
            raise HTTPException(status_code=503, detail="The camera worker is not running.")
        data = runtime.latest_annotated_jpeg()
        if data is None:
            raise HTTPException(status_code=409, detail="No frame is available to snapshot yet.")
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        filename = f"{camera.id}_{stamp}.jpg"
        target = data_directory / "snapshots" / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return {
            "ok": True,
            "filename": filename,
            "url": f"/api/snapshots/{filename}",
            "bytes": len(data),
            "timestamp": iso_now(),
        }

    @app.get("/api/snapshots/{filename}")
    async def serve_snapshot(filename: str):
        if not SAFE_FILENAME_RE.match(filename) or "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=422, detail="Invalid snapshot filename.")
        target = data_directory / "snapshots" / filename
        if not target.exists():
            raise HTTPException(status_code=404, detail="Snapshot not found.")
        return FileResponse(target, media_type="image/jpeg", filename=filename)

    # ------------------------------------------------------ events and trends
    @app.get("/api/events")
    async def get_events(
        camera_id: str | None = None,
        limit: int = Query(default=40, ge=1, le=200),
    ):
        resolved = _safe_camera_or_all(manager, camera_id)
        if resolved is None:
            raise HTTPException(status_code=422, detail="Choose a single camera for events.")
        return {
            "camera_id": resolved,
            "events": storage.recent_events(resolved, limit=limit),
            "total": storage.event_count(resolved),
        }

    @app.get("/api/trends")
    async def get_trends(
        camera_id: str | None = None,
        hours: float = Query(default=24.0, ge=0.1, le=720.0),
        bucket_minutes: int | None = Query(default=None, ge=1, le=1440),
    ):
        resolved = _safe_camera_or_all(manager, camera_id)
        if resolved is None:
            raise HTTPException(status_code=422, detail="Choose a single camera for trends.")
        points = storage.trend(resolved, hours=hours, bucket_minutes=bucket_minutes)
        effective_bucket = bucket_minutes or max(1, min(60, int(round(hours * 60.0 / 48.0))))
        return {
            "camera_id": resolved,
            "hours": hours,
            "bucket_minutes": effective_bucket,
            "points": points,
            "sample_count": storage.sample_count(resolved),
        }

    @app.get("/api/export/samples.csv")
    async def export_samples(camera_id: str | None = None):
        resolved = _safe_camera_or_all(manager, camera_id)
        content = storage.export_samples_csv(resolved)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        label = resolved or "all"
        filename = f"parksense_samples_{label}_{stamp}.csv"
        return Response(
            content=content,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/export/events.csv")
    async def export_events(camera_id: str | None = None):
        resolved = _safe_camera_or_all(manager, camera_id)
        content = storage.export_events_csv(resolved)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        label = resolved or "all"
        filename = f"parksense_events_{label}_{stamp}.csv"
        return Response(
            content=content,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return app

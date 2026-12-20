"""Configuration models, validation and persistence for ParkSense.

The configuration is deliberately human-editable YAML.  The web UI writes the
same file, so hand-written comments are normalised away after the first save
from the dashboard.  The example template in ``configs/cameras.example.yaml``
is the recommended place to keep documentation comments.
"""

from __future__ import annotations

import math
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

UTC = UTC
BAY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,23}$")


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_now() -> str:
    return utc_now().isoformat(timespec="seconds")


class ConfigError(RuntimeError):
    """Raised when a configuration file cannot be read or validated."""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SourceConfig(StrictModel):
    type: Literal["image", "video"]
    path: str = Field(min_length=1, description="Absolute path or path relative to this YAML file.")
    loop: bool = True
    max_fps: float = Field(default=12.0, ge=1.0, le=60.0)

    @field_validator("path")
    @classmethod
    def _clean_path(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("source.path cannot be empty")
        return value


class BayBaseline(StrictModel):
    edge_mean: float = Field(ge=0.0, le=1.0)
    edge_std: float = Field(ge=0.0, le=1.0)


class BaselineConfig(StrictModel):
    """An empty-lot reference image plus per-bay edge statistics."""

    path: str | None = None
    captured_at: datetime | None = None
    image_size: list[int] | None = None
    sha256: str | None = None
    bays: dict[str, BayBaseline] = Field(default_factory=dict)

    @field_validator("image_size")
    @classmethod
    def _size(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return value
        if len(value) != 2 or value[0] <= 0 or value[1] <= 0:
            raise ValueError("baseline.image_size must be [width, height]")
        return [int(value[0]), int(value[1])]


class BayConfig(StrictModel):
    id: str = Field(min_length=1, max_length=24)
    name: str = Field(default="", max_length=64)
    polygon: list[list[float]] = Field(min_length=3, max_length=40)
    enabled: bool = True
    notes: str = Field(default="", max_length=200)

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        value = value.strip()
        if not BAY_ID_RE.match(value):
            raise ValueError(
                "bay id must be 1-24 characters: letters, digits, '-' or '_' "
                "and start with a letter or digit"
            )
        return value

    @field_validator("polygon")
    @classmethod
    def _polygon(cls, value: list[list[float]]) -> list[list[float]]:
        cleaned: list[list[float]] = []
        for point in value:
            if len(point) != 2:
                raise ValueError("each polygon point must be [x, y]")
            x, y = float(point[0]), float(point[1])
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("polygon coordinates must be finite")
            if x < 0 or y < 0:
                raise ValueError("polygon coordinates must be non-negative image pixels")
            cleaned.append([round(x, 2), round(y, 2)])
        area = abs(
            sum(
                cleaned[i][0] * cleaned[(i + 1) % len(cleaned)][1]
                - cleaned[(i + 1) % len(cleaned)][0] * cleaned[i][1]
                for i in range(len(cleaned))
            )
            / 2.0
        )
        if area < 16:
            raise ValueError("polygon is too small; draw a real parking bay")
        return cleaned

    @model_validator(mode="after")
    def _name(self) -> BayConfig:
        if not self.name.strip():
            self.name = self.id
        return self


class DetectionConfig(StrictModel):
    """Evidence fusion and threshold settings.

    Defaults are starting points, not universal truths.  They are adapted per
    bay when an empty-lot baseline is captured.  All values are editable in the
    dashboard or the YAML file.
    """

    canny_low: int = Field(default=60, ge=0, le=255)
    canny_high: int = Field(default=160, ge=0, le=255)
    blur_kernel: int = Field(default=5, ge=1, le=21)
    mask_erode_px: int = Field(default=3, ge=0, le=30)

    edge_low: float = Field(default=0.025, ge=0.0, le=1.0)
    edge_high: float = Field(default=0.12, ge=0.0, le=1.0)
    foreground_low: float = Field(default=0.06, ge=0.0, le=1.0)
    foreground_high: float = Field(default=0.35, ge=0.0, le=1.0)
    reference_low: float = Field(default=0.03, ge=0.0, le=1.0)
    reference_high: float = Field(default=0.16, ge=0.0, le=1.0)
    reference_pixel_threshold: int = Field(default=18, ge=1, le=100)

    weight_edge: float = Field(default=0.45, ge=0.0, le=1.0)
    weight_foreground: float = Field(default=0.30, ge=0.0, le=1.0)
    weight_reference: float = Field(default=0.25, ge=0.0, le=1.0)

    occupied_threshold: float = Field(default=0.62, ge=0.5, le=0.95)
    free_threshold: float = Field(default=0.38, ge=0.05, le=0.5)
    disagreement_penalty: float = Field(default=0.35, ge=0.0, le=1.0)

    edge_baseline_sigma: float = Field(default=2.0, ge=0.0, le=6.0)
    edge_baseline_floor: float = Field(default=0.004, ge=0.0, le=0.1)
    edge_scale_floor: float = Field(default=0.015, ge=0.001, le=0.2)

    background_history: int = Field(default=500, ge=30, le=5000)
    background_var_threshold: float = Field(default=24.0, ge=1.0, le=200.0)
    background_learning_rate: float = Field(default=0.0005, gt=0.0, le=0.2)
    warmup_frames: int = Field(default=8, ge=0, le=180)
    illumination_normalize: bool = True
    min_bay_area_px: int = Field(default=400, ge=25, le=500000)

    baseline: BaselineConfig = Field(default_factory=BaselineConfig)

    @field_validator("blur_kernel")
    @classmethod
    def _odd_blur(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("blur_kernel must be odd")
        return value

    @model_validator(mode="after")
    def _ranges(self) -> DetectionConfig:
        if self.canny_low >= self.canny_high:
            raise ValueError("canny_low must be smaller than canny_high")
        for low_name, high_name in (
            ("edge_low", "edge_high"),
            ("foreground_low", "foreground_high"),
            ("reference_low", "reference_high"),
        ):
            low = float(getattr(self, low_name))
            high = float(getattr(self, high_name))
            if low >= high:
                raise ValueError(f"{low_name} must be smaller than {high_name}")
        if self.free_threshold >= self.occupied_threshold:
            raise ValueError("free_threshold must be smaller than occupied_threshold")
        if self.occupied_threshold - self.free_threshold < 0.04:
            raise ValueError("leave at least a 0.04 gap between free and occupied thresholds")
        if self.weight_edge + self.weight_foreground + self.weight_reference <= 0:
            raise ValueError("at least one evidence weight must be positive")
        return self


class SmoothingConfig(StrictModel):
    alpha: float = Field(default=0.35, gt=0.0, le=1.0)
    enter_frames: int = Field(default=4, ge=1, le=120)
    exit_frames: int = Field(default=6, ge=1, le=120)
    uncertain_after: int = Field(default=3, ge=1, le=120)


class StabilityConfig(StrictModel):
    enabled: bool = True
    analysis_width: int = Field(default=320, ge=80, le=960)
    max_shift_px: float = Field(default=1.5, ge=0.0, le=30.0)
    max_frame_diff: float = Field(default=0.08, ge=0.0, le=1.0)
    unstable_frames: int = Field(default=3, ge=1, le=30)
    blur_min_variance: float = Field(default=18.0, ge=0.0, le=2000.0)


class LoggingConfig(StrictModel):
    enabled: bool = True
    sample_interval_seconds: float = Field(default=10.0, ge=1.0, le=3600.0)


class CameraConfig(StrictModel):
    id: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=100)
    location: str = Field(default="", max_length=120)
    source: SourceConfig
    bays: list[BayConfig] = Field(default_factory=list)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    smoothing: SmoothingConfig = Field(default_factory=SmoothingConfig)
    stability: StabilityConfig = Field(default_factory=StabilityConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    synthetic: bool = False
    notes: str = Field(default="", max_length=500)

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        value = value.strip()
        if not re.match(r"^[a-z0-9][a-z0-9_-]{0,39}$", value):
            raise ValueError("camera id must be lowercase letters, digits, '-' or '_'")
        return value

    @model_validator(mode="after")
    def _unique_bays(self) -> CameraConfig:
        ids = [bay.id for bay in self.bays]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            raise ValueError(f"duplicate bay id(s): {', '.join(duplicates)}")
        return self


class AppConfig(StrictModel):
    version: int = 1
    default_camera: str | None = None
    cameras: list[CameraConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_cameras(self) -> AppConfig:
        ids = [camera.id for camera in self.cameras]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            raise ValueError(f"duplicate camera id(s): {', '.join(duplicates)}")
        if self.default_camera and self.default_camera not in ids:
            raise ValueError("default_camera does not match any camera id")
        return self


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(
            f"Configuration file not found: {path}. Copy configs/cameras.example.yaml "
            "to configs/cameras.yaml before starting the dashboard."
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    try:
        return AppConfig.model_validate(raw)
    except Exception as exc:  # pydantic.ValidationError has a useful string form
        raise ConfigError(f"Invalid configuration in {path}:\n{exc}") from exc


def save_config(path: str | Path, config: AppConfig) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = config.model_dump(mode="json", exclude_none=False)
    header = (
        "# ParkSense camera configuration\n"
        "# Edit in the dashboard or by hand. Paths are relative to this file.\n"
        "# This file is rewritten by the dashboard; comments are not preserved.\n\n"
    )
    text = header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    os.replace(tmp, path)


def resolve_path(config_path: str | Path, value: str | Path) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (Path(config_path).resolve().parent / candidate).resolve()


def relative_path(config_path: str | Path, value: str | Path) -> str:
    """Return a portable POSIX-style path relative to the config file."""
    try:
        rel = os.path.relpath(Path(value).resolve(), Path(config_path).resolve().parent)
    except ValueError:
        return str(Path(value).resolve())
    return rel.replace("\\", "/")


def config_warnings(
    config: AppConfig,
    config_path: str | Path,
    image_size: tuple[int, int] | None = None,
    camera_id: str | None = None,
) -> list[dict[str, str]]:
    """Human-readable, non-fatal validation warnings for the dashboard."""

    warnings: list[dict[str, str]] = []
    cameras = [c for c in config.cameras if camera_id is None or c.id == camera_id]
    if not config.cameras:
        warnings.append(
            {
                "level": "error",
                "camera_id": "",
                "message": "No cameras are configured. Select a public image in the Dataset tab or add a camera to configs/cameras.yaml.",
            }
        )
    for camera in cameras:
        source = resolve_path(config_path, camera.source.path)
        if not source.exists():
            warnings.append(
                {
                    "level": "error",
                    "camera_id": camera.id,
                    "message": f"Source media does not exist: {source}",
                }
            )
        if not camera.bays:
            warnings.append(
                {
                    "level": "warning",
                    "camera_id": camera.id,
                    "message": "No parking bays configured. Open Calibrate to draw them.",
                }
            )
        baseline = camera.detection.baseline
        if baseline.path:
            baseline_file = resolve_path(config_path, baseline.path)
            if not baseline_file.exists():
                warnings.append(
                    {
                        "level": "error",
                        "camera_id": camera.id,
                        "message": f"Baseline image is missing: {baseline_file}",
                    }
                )
            if baseline.image_size and image_size and tuple(baseline.image_size) != tuple(image_size):
                warnings.append(
                    {
                        "level": "warning",
                        "camera_id": camera.id,
                        "message": (
                            "Baseline resolution differs from the current frame. Re-capture the "
                            "baseline or check the camera resolution."
                        ),
                    }
                )
        elif camera.bays:
            warnings.append(
                {
                    "level": "info",
                    "camera_id": camera.id,
                    "message": (
                        "No empty-lot baseline. Detection falls back to edge/foreground evidence "
                        "and confidence is capped. Capture an empty frame for best results."
                    ),
                }
            )
        if image_size and camera.bays:
            width, height = image_size
            outside = [
                bay.id
                for bay in camera.bays
                if any(x > width + 1 or y > height + 1 for x, y in bay.polygon)
            ]
            if outside:
                warnings.append(
                    {
                        "level": "error",
                        "camera_id": camera.id,
                        "message": f"Bay polygons outside the {width}x{height} frame: {', '.join(outside)}",
                    }
                )
        # Overlap check (cv2-based, no extra geometry dependency at import time).
        if len(camera.bays) > 1:
            from .geometry import polygon_iou

            for i, first in enumerate(camera.bays):
                for second in camera.bays[i + 1 :]:
                    iou = polygon_iou(first.polygon, second.polygon)
                    if iou > 0.25:
                        warnings.append(
                            {
                                "level": "warning",
                                "camera_id": camera.id,
                                "message": (
                                    f"Bays {first.id} and {second.id} overlap by {iou:.0%}. "
                                    "Overlapping bays can be counted twice."
                                ),
                            }
                        )
        if camera.source.type == "image":
            warnings.append(
                {
                    "level": "info",
                    "camera_id": camera.id,
                    "message": (
                        "Still-image mode: temporal smoothing and background modelling are off; "
                        "each result is a single-frame estimate."
                    ),
                }
            )
    return warnings


class ConfigStore:
    """Thread-safe access to the YAML config file."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self._lock = RLock()
        self._config = load_config(self.path)

    @property
    def config(self) -> AppConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def reload(self) -> AppConfig:
        with self._lock:
            self._config = load_config(self.path)
            return self._config.model_copy(deep=True)

    def save(self, config: AppConfig | None = None) -> AppConfig:
        with self._lock:
            if config is not None:
                self._config = AppConfig.model_validate(config.model_dump(mode="python"))
            save_config(self.path, self._config)
            return self._config.model_copy(deep=True)

    def get_camera(self, camera_id: str) -> CameraConfig:
        with self._lock:
            for camera in self._config.cameras:
                if camera.id == camera_id:
                    return camera.model_copy(deep=True)
        raise KeyError(f"Unknown camera id: {camera_id}")

    def replace_camera(self, camera: CameraConfig) -> AppConfig:
        with self._lock:
            cameras = [
                camera.model_copy(deep=True) if c.id == camera.id else c
                for c in self._config.cameras
            ]
            if not any(c.id == camera.id for c in self._config.cameras):
                raise KeyError(f"Unknown camera id: {camera.id}")
            updated = AppConfig(
                version=self._config.version,
                default_camera=self._config.default_camera,
                cameras=cameras,
            )
            self._config = updated
            save_config(self.path, updated)
            return updated.model_copy(deep=True)

    def set_default_camera(self, camera_id: str) -> AppConfig:
        with self._lock:
            if not any(c.id == camera_id for c in self._config.cameras):
                raise KeyError(f"Unknown camera id: {camera_id}")
            self._config = AppConfig(
                version=self._config.version,
                default_camera=camera_id,
                cameras=self._config.cameras,
            )
            save_config(self.path, self._config)
            return self._config.model_copy(deep=True)

    def resolve(self, value: str | Path) -> Path:
        return resolve_path(self.path, value)

    def to_relative(self, value: str | Path) -> str:
        return relative_path(self.path, value)

    def warnings(self, image_size: tuple[int, int] | None = None, camera_id: str | None = None) -> list[dict[str, str]]:
        return config_warnings(self.config, self.path, image_size=image_size, camera_id=camera_id)


def camera_summary(camera: CameraConfig, config_path: str | Path) -> dict[str, Any]:
    source = resolve_path(config_path, camera.source.path)
    return {
        "id": camera.id,
        "name": camera.name,
        "location": camera.location,
        "synthetic": camera.synthetic,
        "source_type": camera.source.type,
        "source_path": camera.source.path,
        "source_exists": source.exists(),
        "bay_count": len([bay for bay in camera.bays if bay.enabled]),
        "has_baseline": bool(
            camera.detection.baseline.path
            and resolve_path(config_path, camera.detection.baseline.path).exists()
        ),
    }

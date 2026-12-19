"""Shared data structures and exception types.

All exception messages are written to be shown directly to an end user
(CLI or web UI), so they say what went wrong *and* what to try next.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class CoinCounterError(Exception):
    """Base class for all expected, user-facing errors."""


class ImageLoadError(CoinCounterError):
    """The image could not be read or is unusable."""


class ConfigError(CoinCounterError):
    """The configuration is malformed or incomplete."""


class CalibrationError(CoinCounterError):
    """The reference object could not be found or was ambiguous."""


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass
class Circle:
    """A circle in ORIGINAL image pixel coordinates."""

    x: float
    y: float
    r: float


@dataclass
class Issue:
    """A user-visible message. severity is one of: info | warning | error."""

    code: str
    severity: str
    message: str


@dataclass
class Calibration:
    mode: str
    ok: bool
    px_per_mm: Optional[float] = None
    reference_description: str = ""
    reference_polygon: Optional[List[List[float]]] = None  # rectangle corners
    reference_circle: Optional[Circle] = None
    reference_circle_index: Optional[int] = None  # index in the detected list
    details: Dict[str, Any] = field(default_factory=dict)
    issues: List[Issue] = field(default_factory=list)


@dataclass
class CoinResult:
    id: int
    x: float
    y: float
    radius_px: float
    diameter_px: float
    diameter_mm: Optional[float]
    denomination_id: Optional[str]
    label: str
    value: Optional[float]
    confidence: float
    # classified | classified_by_color | ambiguous | unclassified | uncalibrated
    status: str
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    color_hsv: Optional[List[float]] = None
    appearance: Optional[str] = None
    appearance_features: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    source: str
    image_width: int
    image_height: int
    status: str  # ok | partial | failed
    calibration: Calibration
    coins: List[CoinResult]
    summary: Dict[str, Any]
    issues: List[Issue]
    n_raw_circles: int = 0
    n_excluded_circles: int = 0
    config_used: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
